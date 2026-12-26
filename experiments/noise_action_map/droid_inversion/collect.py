"""droid_inversion S2 (GPU, one model): flow reversal on the DROID checkpoints.

Per noise_diversity frame: K samples -> modes (noise_diversity definition); FlowDAgger inversion of 8 own samples, the logged chunk and
one medoid per mode; round trip; at choice states, inverted and original mode noises decoded at the frame 8 steps
later; on --n-edit states, inversion of edits (one-dim push, Cartesian push).

    python -m experiments.noise_action_map.droid_inversion.collect --config pi05_droid \
        --checkpoint .local/cache/openpi/openpi-assets/checkpoints/pi05_droid --out runs/noise_action_map/droid_inversion/pi05_droid
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from experiments.policy_modes.noise_diversity.analyze import kmeans2
from rid.droid_data import fk
from rid.droid_backend import ENV_DIM, DroidBackend, droid_obs

H_EXEC, N_OWN, N_RAND = 8, 8, 8
PUSH = 0.3            # one-dim push, internal units, every row
CART_CM = 2.0         # Cartesian push over H_EXEC steps
AXES = [(a, s) for a in range(3) for s in (1, -1)]


def displacement(E, q0, scale, tool):
    """E (n, H, 8) env actions -> hand displacement (n, 3) cm over H_EXEC steps (noise_diversity mapping)."""
    v = np.clip(E[:, :H_EXEC, :7], -1, 1)
    q = q0[None, None] + np.cumsum(v * scale, axis=1)
    return (fk(q[:, -1], tool) - fk(q0, tool)[None]) * 100


def modes(D, g):
    """noise_diversity definition: gripper split if its minority >= 20 %, else 2-means on displacement; choice flag."""
    gmin = min((g > 0).mean(), (g <= 0).mean())
    lab, kind = ((g > 0).astype(int), "gripper") if gmin >= 0.2 else (kmeans2(D), "motion")
    if lab.min() == lab.max():
        return lab, kind, False, 0.0
    mu = np.stack([D[lab == k].mean(0) for k in (0, 1)])
    gap = float(np.linalg.norm(mu[0] - mu[1]))
    minority = min(lab.mean(), 1 - lab.mean())
    return lab, kind, bool(minority >= 0.2 and (kind == "gripper" or gap >= 2.0)), gap


def pos_jacobian(q, tool, h=1e-5):
    J = np.zeros((3, 7))
    p0 = fk(q, tool)
    for j in range(7):
        dq = np.zeros(7)
        dq[j] = h
        J[:, j] = (fk(q + dq, tool) - p0) / h
    return J


def typ(z, H):
    """|z|^2/n over the action block (rows 0..H-1, dims 0-7) and over everything."""
    return np.array([float((z[..., :ENV_DIM] ** 2).mean()), float((z ** 2).mean())])


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--frames", default="runs/policy_modes/noise_diversity/finetuned/frames.npz")
    p.add_argument("--chunks", default="runs/noise_action_map/droid_inversion/chunks.npz")
    p.add_argument("--calib", default="runs/policy_modes/noise_diversity/finetuned/calib.json")
    p.add_argument("--out", required=True)
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--n-edit", type=int, default=40)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--force-choice", action="store_true", help="smoke only: treat any 2-cluster split as a choice")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "raw.npz").exists():
        raise SystemExit(f"{out}/raw.npz exists; use a new --out")
    F, C = np.load(a.frames), np.load(a.chunks)
    calib = json.load(open(a.calib))
    scale, tool = np.asarray(calib["jv_scale"]), float(calib["fk_tool"])
    be = DroidBackend(a.config, a.checkpoint, a.batch)
    H = be.H
    N = len(F["t"]) if not a.limit else min(a.limit, len(F["t"]))
    edit_idx = set(np.linspace(0, N - 1, min(a.n_edit, N)).round().astype(int).tolist())
    rng = np.random.default_rng(0)
    Zr = rng.standard_normal((N_RAND, H, be.internal_dim)).astype(np.float32)   # shared random noises for t+8
    R = {k: [] for k in ("own_err", "own_cos", "own_typ", "samp_typ", "demo_err", "demo_typ", "demo_near", "demo_ok",
                         "D", "g", "lab", "choice", "gap", "kind", "first_cos")}
    M = {k: [] for k in ("state", "medoid", "D_t", "D_next", "zinv_typ", "rt_err", "zcos_orig")}
    Ed = {k: [] for k in ("state", "dz", "da", "typ", "rt_err", "base_typ")}
    checks = {}
    t0 = time.monotonic()
    for i in range(N):
        q0 = F["joint"][i]
        ctx = be.context(droid_obs(F["front"][i], F["wrist"][i], q0, F["gripper"][i], F["prompt"][i]))
        if i == 0:
            checks["sampler_err"], checks["env_roundtrip_err"] = be.check_sampler(ctx)
        Z = rng.standard_normal((a.k, H, be.internal_dim)).astype(np.float32)
        X = be.denoise(ctx, Z)
        if i == 0:
            checks["determinism"] = float(np.abs(be.denoise(ctx, Z[:a.batch]) - X[:a.batch]).max())
        E = np.stack([be.to_env(x, ctx.state) for x in X])
        D = displacement(E, q0, scale, tool)
        g = np.where(E[:, :H_EXEC, 7].mean(1) > 0.5, 1, -1)
        lab, kind, choice, gap = modes(D, g)
        if a.force_choice and 0 < lab.mean() < 1:
            choice = True
        m, lg = E[:, 0, :7].mean(0), C["act"][i, 0, :7]
        R["first_cos"].append(float(m @ lg / (np.linalg.norm(m) * np.linalg.norm(lg) + 1e-9)))
        # ---------- inversion batch: own samples, logged chunk, mode medoids
        batch = [X[j] for j in range(N_OWN)]
        demo_ok = bool(C["act_len"][i] >= H)
        if demo_ok:
            xd = X[0].copy()                                       # padded dims kept from a model sample
            xd[:, :ENV_DIM] = be.to_internal(C["act"][i, :H], ctx.state)
            batch.append(xd)
        med = []
        if choice:
            for k in (0, 1):
                idx = np.flatnonzero(lab == k)
                mu = D[idx].mean(0)
                med.append(int(idx[np.argmin(np.linalg.norm(D[idx] - mu, axis=1))]))
                batch.append(X[med[-1]])
        B = np.stack(batch)
        Zi = be.invert(ctx, B, "perstep_fp")
        Xr = be.denoise(ctx, Zi)
        err = lambda u, v: float(np.linalg.norm((u - v)[:H_EXEC, :ENV_DIM]) / (np.linalg.norm(v[:H_EXEC, :ENV_DIM]) + 1e-9))
        R["own_err"].append([err(Xr[j], B[j]) for j in range(N_OWN)])
        R["own_cos"].append([float(Zi[j].ravel() @ Z[j].ravel() / (np.linalg.norm(Zi[j]) * np.linalg.norm(Z[j])))
                             for j in range(N_OWN)])
        R["own_typ"].append([typ(Zi[j], H) for j in range(N_OWN)])
        R["samp_typ"].append([typ(Z[j], H) for j in range(N_OWN)])
        R["demo_ok"].append(demo_ok)
        if demo_ok:
            R["demo_err"].append(err(Xr[N_OWN], B[N_OWN]))
            R["demo_typ"].append(typ(Zi[N_OWN], H))
            xs = X[:, :H_EXEC, :ENV_DIM].reshape(a.k, -1)
            dd = np.linalg.norm(xs - B[N_OWN][:H_EXEC, :ENV_DIM].ravel(), axis=1).min()
            pair = np.linalg.norm(xs[:, None] - xs[None], axis=-1)[np.triu_indices(a.k, 1)]
            R["demo_near"].append(float(dd / np.median(pair)))
        else:
            R["demo_err"].append(np.nan)
            R["demo_typ"].append(np.full(2, np.nan))
            R["demo_near"].append(np.nan)
        for k in ("D", "g", "lab", "choice", "gap", "kind"):
            R[k].append(locals()[k])
        # ---------- choice states: inverted vs original mode noises at t and t+8
        if choice and C["next_valid"][i]:
            o = N_OWN + int(demo_ok)
            ctx2 = be.context(droid_obs(C["next_front"][i], C["next_wrist"][i], C["next_joint"][i],
                                        C["next_gripper"][i], F["prompt"][i]))
            Z2 = np.concatenate([Zi[o:o + 2], Z[med], Zr])          # inv A, inv B, orig A, orig B, random x8
            E2 = np.stack([be.to_env(x, ctx2.state) for x in be.denoise(ctx2, Z2)])
            M["state"].append(i)
            M["medoid"].append(med)
            M["D_t"].append(np.stack([displacement(be.to_env(Xr[o + k], ctx.state)[None], q0, scale, tool)[0]
                                      for k in (0, 1)] + [D[med[0]], D[med[1]]]))
            M["D_next"].append(displacement(E2, C["next_joint"][i], scale, tool))
            M["zinv_typ"].append([typ(Zi[o + k], H) for k in (0, 1)])
            M["rt_err"].append([err(Xr[o + k], B[o + k]) for k in (0, 1)])
            M["zcos_orig"].append([float(Zi[o + k].ravel() @ Z[med[k]].ravel() /
                                         (np.linalg.norm(Zi[o + k]) * np.linalg.norm(Z[med[k]]))) for k in (0, 1)])
        # ---------- edits
        if i in edit_idx:
            base, zb, eb = X[0], Zi[0], E[0]
            edits = []
            for d in range(ENV_DIM):                                  # one-dim push, internal units
                x = base.copy()
                x[:, d] += PUSH
                edits.append(x)
            Jp = np.linalg.pinv(pos_jacobian(q0, tool))
            for ax, s in AXES:                                         # Cartesian push through the Panda Jacobian
                dp = np.zeros(3)
                dp[ax] = s * CART_CM / 100 / H_EXEC
                dv = (Jp @ dp) / scale
                e2 = eb.copy()
                e2[:, :7] += dv
                x = base.copy()
                x[:, :ENV_DIM] += be.to_internal(e2, ctx.state) - be.to_internal(eb, ctx.state)
                edits.append(x)
            Xe = np.stack(edits)
            Ze = be.invert(ctx, Xe, "perstep_fp")
            Xer = be.denoise(ctx, Ze)
            Ed["state"].append(i)
            Ed["dz"].append((Ze - zb[None]).astype(np.float32))
            Ed["da"].append((Xe - base[None]).astype(np.float32))
            Ed["typ"].append([typ(z, H) for z in Ze])
            Ed["rt_err"].append([float(np.linalg.norm((Xer[k] - Xe[k])[:H_EXEC, :ENV_DIM]) /
                                       (np.linalg.norm((Xe[k] - base)[:H_EXEC, :ENV_DIM]) + 1e-9)) for k in range(len(Xe))])
            Ed["base_typ"].append(typ(zb, H))
        if i % 10 == 0 or i == N - 1:
            el = time.monotonic() - t0
            print(f"[droid_inversion] {a.config} {i + 1}/{N} choice={choice} own_err={np.median(R['own_err'][-1]):.4f} "
                  f"demo_err={R['demo_err'][-1]:.4f} demo_typ={np.round(R['demo_typ'][-1], 2)} "
                  f"own_typ={np.round(np.median(R['own_typ'][-1], 0), 2)} {el:.0f}s, ~{el / (i + 1) * (N - i - 1) / 60:.0f} min left",
                  flush=True)
    arrays = {f"r_{k}": np.asarray(v) for k, v in R.items()}
    arrays.update({f"m_{k}": np.asarray(v) for k, v in M.items()})
    arrays.update({f"e_{k}": np.asarray(v) for k, v in Ed.items()})
    info = dict(config=a.config, H=H, K=a.k, N=N, checks=checks, push=PUSH, cart_cm=CART_CM, axes=AXES,
                edit_names=[f"joint{d + 1}" if d < 7 else "gripper" for d in range(ENV_DIM)] +
                           [f"{'+' if s > 0 else '-'}{'xyz'[ax]}" for ax, s in AXES])
    np.savez_compressed(out / "raw.npz", info_json=json.dumps(info), **arrays)
    print(f"[droid_inversion] checks {checks}")
    print(f"===== droid_inversion collect wrote {out}", flush=True)


if __name__ == "__main__":
    main()
