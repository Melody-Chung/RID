"""avoiding_pi05 (inversion) step 2 (GPU): inversion on the D3IL-fine-tuned pi0.5 (avoiding_pi05's checkpoint and input format).

    python -m experiments.multimodal_policies.avoiding_pi05.invert_pi05 --states runs/multimodal_policies/avoiding_pi05/inversion/states.npz --out runs/multimodal_policies/avoiding_pi05/inversion/full/pi05.npz [--limit 2]"""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from rid.backend import Ctx, FlowBackend
from rid.deps import PI05_AVOIDING
from rid.pi0_libero import build_flow
from experiments.multimodal_policies.avoiding_pi05.inversion_common import (EDIT, EDITS, N_OWN, load_states, rel_err, shared_noise,
    swap_demos, wrong_index)

PROMPT = "avoid the obstacles and reach the goal"


class D3ILBackend(FlowBackend):
    env_dim = 2

    def __init__(self, checkpoint, batch, fp):
        import jax
        import jax.numpy as jnp
        from openpi.models import model as model_mod
        from openpi import transforms
        from experiments.multimodal_policies.avoiding_pi05.policy import load
        self._jax, self._jnp, self._model_mod, self.batch = jax, jnp, model_mod, batch
        self.pol, _ = load(checkpoint, 10, True, "zeros")
        m = self.pol._model
        self.H, self.internal_dim = m.action_horizon, m.action_dim
        state, self._fns = build_flow(m, 10, fp)
        self.inverter = SimpleNamespace(_state=state)
        leaves = []                                               # the Normalize / Unnormalize steps hold the action statistics
        for t in self.pol._input_transform.transforms:
            if isinstance(t, transforms.Normalize):
                leaves.append(t)
        st = leaves[0].norm_stats["actions"]
        self.lo, self.hi = np.asarray(st.q01)[:2], np.asarray(st.q99)[:2]

    def context(self, image, state):
        jax, jnp = self._jax, self._jnp
        obs = {"observation/image": image, "observation/state": np.asarray(state, np.float32), "prompt": PROMPT}
        x = self.pol._input_transform(jax.tree.map(lambda v: v, obs))
        x = self._model_mod.Observation.from_dict(jax.tree.map(lambda v: jnp.asarray(v)[None], x))
        return Ctx(obs=obs, state=obs["observation/state"], payload=SimpleNamespace(pi0_obs=x, rep=jax.tree.map(lambda v: jnp.repeat(v, self.batch, axis=0), x)))

    def norm(self, a):
        return (np.asarray(a, np.float64) - self.lo) / (self.hi - self.lo + 1e-6) * 2 - 1

    def unnorm(self, x):
        return (np.asarray(x, np.float64) + 1) / 2 * (self.hi - self.lo + 1e-6) + self.lo


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=str(PI05_AVOIDING))
    p.add_argument("--states", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--fp", type=int, default=5)
    p.add_argument("--method", default="perstep_fp")
    p.add_argument("--limit", type=int, default=0, help="first N demos only (smoke)")
    a = p.parse_args()
    out = Path(a.out)
    assert not out.exists(), f"{out} exists"
    out.parent.mkdir(parents=True, exist_ok=True)
    S, t0 = load_states(a.states, a.limit), time.monotonic()
    be = D3ILBackend(a.checkpoint, a.batch, a.fp)
    H, D = be.H, be.internal_dim
    Zs, wrong, n = shared_noise(H, D), wrong_index(S), len(S["row"])
    X_demo = np.stack([be.norm(x[:H]) for x in S["act"]]).astype(np.float32)
    R = {k: [None] * n for k in ("z_demo", "err_demo", "z_wrong", "err_wrong", "z_own", "err_own", "z_edit", "err_edit", "x_samp", "x_swap")}
    start = np.flatnonzero(S["row"] == 0)
    sw = np.concatenate(swap_demos(S))
    chk, pad, ctx0 = {}, None, None
    for i in np.concatenate([start, np.flatnonzero(S["row"] > 0)]):
        first = i == start[0]
        if S["row"][i] == 0:                                      # one observation for all demos at the start
            if ctx0 is None:
                ctx0 = be.context(S["image"][i], np.concatenate([S["des"][i], S["cur"][i]]))
            ctx = ctx0
        else:
            ctx = be.context(S["image"][i], np.concatenate([S["des"][i], S["cur"][i]]))
        if first or S["row"][i] > 0:
            X = be.denoise(ctx, Zs)
        if first:
            chk["determinism"] = float(np.abs(be.denoise(ctx, Zs[: a.batch]) - X[: a.batch]).max())
            ref = be.pol.infer(ctx.obs, noise=Zs[0])["actions"]
            chk["openpi_sampler_cm"] = float(100 * np.abs(np.asarray(ref)[:, :2] - be.unnorm(X[0, :, :2])).max())
            chk["pad_abs_max"] = float(np.abs(X[:, :, 2:]).max())
        full = lambda x2, like: np.concatenate([x2, like[:, 2:]], -1)
        base = X[0]
        B = [full(X_demo[i], base), full(X_demo[wrong[i]], base)]
        if first or S["row"][i] > 0:
            B += list(X[:N_OWN])
            for _, d, s in EDITS:
                e = base.copy()
                e[:, d] += s * EDIT
                B.append(e)
        B = np.stack(B).astype(np.float32)
        Z = be.invert(ctx, B, a.method)
        E = be.denoise(ctx, Z)
        err = rel_err(E[:, :, :2], B[:, :, :2])
        R["z_demo"][i], R["err_demo"][i], R["z_wrong"][i], R["err_wrong"][i] = Z[0, :, :2], err[0], Z[1, :, :2], err[1]
        if len(B) > 2:
            keep = dict(z_own=Z[2:2 + N_OWN, :, :2], err_own=err[2:2 + N_OWN], z_edit=Z[2 + N_OWN:, :, :2], x_samp=X[:, :, :2],
                        err_edit=rel_err(E[2 + N_OWN:, :, :2], B[2 + N_OWN:, :, :2], np.repeat(base[None, :, :2], 4, 0)))
        for k, v in keep.items():
            R[k][i] = v
        if S["row"][i] == 0 and i in sw:
            pad = pad or {}
            pad[i] = Z[0]
        if S["row"][i] > 0:
            R["x_swap"][i] = be.denoise(ctx, np.stack([pad[j] for j in sw]))[:, :, :2]
        else:
            R["x_swap"][i] = np.zeros((len(sw), H, 2), np.float32)
        if first or (i % 24 == 0):
            print(f"[avoiding_pi05] {sum(v is not None for v in R['z_demo'])}/{n} {time.monotonic() - t0:.0f}s err demo {err[0]:.3f} own {np.median(keep['err_own']):.3f} {chk}", flush=True)
    np.savez_compressed(out, x_demo=X_demo, noise=Zs[:, :, :2], swap_right=np.repeat([False, True], [len(x) for x in swap_demos(S)]),
                        cm_per_unit=100 * (be.hi - be.lo + 1e-6) / 2, zero=be.norm(np.zeros((1, 2)))[0], checks=json.dumps(chk),
                        **{k: np.stack(v).astype(np.float32) for k, v in R.items()}, **{k: S[k] for k in ("demo", "row", "right", "dx", "gap", "des", "cur")})
    print(f"[avoiding_pi05] DONE {time.monotonic() - t0:.0f}s {chk}", flush=True)


if __name__ == "__main__":
    main()
