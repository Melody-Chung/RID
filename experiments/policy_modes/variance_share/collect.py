"""variance_share S1/S2: decode the noise conditions and the full noise -> action Jacobian, one resumable file per state.

    python -m experiments.policy_modes.variance_share.collect --model pi0 --set unseen --out runs/policy_modes/variance_share/full

Per state <out>/<model>_<set>/s<idx>.npz:
  ord, trunc   (256, 8, 7) normalized actions for N(0, I) noise and for noise cut to [-2, 2]
  scale, base  env action = normalized * scale + base
  J            (n_draws, H*32, 8, 7) exact, reverse mode (only on Jacobian states)
  push         (2, 9, 8, 8, 7) normalized actions: direction (max, x), c in CS, base draw; push_v (2, H*32), push_slope (2, 3)
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from experiments.policy_modes.variance_share.common import CS, D, MODELS, N_PUSH, ROWS, SETS, U, Cm, draws, load_states
from experiments.policy_modes.mode_commitment.engine import Engine


def fd_check(eng, z0, J, n=24):
    """Exact Jacobian against central differences (h = 1) along random unit directions."""
    V = np.random.default_rng(5).standard_normal((n, eng.H * D)).astype(np.float32)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    d = V.reshape(n, eng.H, D)
    fd = (eng.integrate(z0 + d, 0) - eng.integrate(z0 - d, 0))[:, :ROWS, :U] / 2
    pr = np.einsum("vn,nrk->vrk", V, J)
    return dict(cos=float((fd * pr).sum() / np.linalg.norm(fd) / np.linalg.norm(pr)), ratio=float(np.linalg.norm(pr) / np.linalg.norm(fd)))


def make_vjp(eng):
    """Exact Jacobian by reverse-mode differentiation of the 10-step sampler: 56 output rows instead of 2 * H * 32 decodes.
    Same velocity field as Engine.from_k (copied, with a scan, because fori_loop with a traced start has no reverse mode)."""
    jax, jnp = eng.jax, eng.jnp
    from flax import nnx
    from openpi.models.pi0 import make_attn_mask
    graph, _ = nnx.split(eng.model)
    K, dt, H = eng.K, 1.0 / eng.K, eng.H

    def run(state, cache, mask, st, z0):
        m = nnx.merge(graph, state)

        def decode(z):
            def step(x, i):
                tokens, valid, ar, adarms = m.embed_suffix(st, x, jnp.full((1,), 1.0 - i * dt))
                attn = jnp.concatenate([jnp.broadcast_to(mask[:, None, :], (1, tokens.shape[1], mask.shape[1])),
                                        make_attn_mask(valid, ar)], axis=-1)
                (_, out), _ = m.PaliGemma.llm([None, tokens], mask=attn, kv_cache=cache,
                                              positions=mask.sum(-1)[:, None] + jnp.cumsum(valid, axis=-1) - 1,
                                              adarms_cond=[None, adarms])
                return x - dt * m.action_out_proj(out[:, -H:]), None
            x, _ = jax.lax.scan(step, z[None], jnp.arange(K))
            return x[0, :ROWS, :U].reshape(-1)

        y, back = jax.vjp(decode, z0)
        J = jax.lax.map(lambda c: back(c)[0], jnp.eye(ROWS * U, dtype=y.dtype), batch_size=14)
        return y, J
    return jax.jit(run)


def jacobian_exact(eng, fn, z0):
    y, J = fn(eng.state, eng.cache, eng.mask, eng.st, eng.jnp.asarray(z0, eng.jnp.float32))
    return np.asarray(y, np.float32).reshape(ROWS, U), np.asarray(J, np.float32).reshape(ROWS * U, -1).T.reshape(-1, ROWS, U)


def jacobian_check(eng, s):
    """jacobian's partial Jacobian (forward difference, h = 2) recomputed for the same state and draw."""
    f, i = s["src"]
    a = np.load(f)
    z0, old = a["z"][i, 0].astype(np.float32), a["J_big"][i].astype(np.float32)[:, :ROWS]
    X = [z0]
    for r in range(10):
        for d in range(7):
            z = z0.copy()
            z[r, d] += 2.0
            X.append(z)
    Y = eng.integrate(np.stack(X), 0)[:, :ROWS, :U]
    new = (Y[1:] - Y[:1]) / 2.0
    return dict(cos=float((new * old).sum() / np.linalg.norm(new) / np.linalg.norm(old)),
                norm_ratio=float(np.linalg.norm(new) / np.linalg.norm(old)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=list(MODELS))
    p.add_argument("--set", required=True, choices=SETS)
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--jac-every", type=int, default=2, help="Jacobian on every n-th state")
    p.add_argument("--jac-extra-every", type=int, default=8, help="3 more draws on every n-th state")
    a = p.parse_args()
    out = Path(a.out) / f"{a.model}_{a.set}"
    out.mkdir(parents=True, exist_ok=True)
    states = load_states(a.set)
    if a.limit:
        states = states[:: max(1, len(states) // a.limit)][: a.limit]
    cfg, ckpt = MODELS[a.model]
    eng = Engine(cfg, ckpt, batch=a.batch)
    H, cm = eng.H, Cm()
    Z, T, P = (x[:, :H] for x in draws())
    vjp = make_vjp(eng)
    print(f"[variance_share] {a.model} {a.set}: H={H} states={len(states)}", flush=True)
    t0 = time.monotonic()
    for i, s in enumerate(states):
        f = out / f"s{i:03d}.npz"
        if f.exists():
            continue
        eng.set_obs(s["obs"])
        X = eng.integrate(np.concatenate([Z, T]), 0)
        meta = dict(episode=s["episode"], task=s["task"], src=[str(x) for x in s["src"]])
        probe = np.zeros((2, ROWS, D), np.float32)
        probe[1] = 1
        e = eng.to_env(probe)[..., :U]
        base, scale = e[0], (e[1] - e[0])
        env = eng.to_env(X[:4, :ROWS])[..., :U]
        meta["affine_err"] = float(np.abs(env - (X[:4, :ROWS, :U] * scale + base)).max())
        save = dict(ord=X[:256, :ROWS, :U], trunc=X[256:, :ROWS, :U], scale=scale, base=base)
        if i % 20 == 0:
            again = eng.integrate(Z[:a.batch], 0)
            meta["det"] = float(np.abs(again - X[:a.batch]).max())
            meta["vs_openpi"] = max(float(np.abs(eng.reference_sample(Z[k])[:ROWS, :U] - X[k, :ROWS, :U]).max()) for k in range(3))
            if a.model == "pi0" and a.set == "unseen":
                meta["jacobian"] = jacobian_check(eng, s)
        if i % a.jac_every == 0:
            t1 = time.monotonic()
            J = [jacobian_exact(eng, vjp, Z[k])[1] for k in (range(4) if i % a.jac_extra_every == 0 else range(1))]
            meta["jac_s"] = (time.monotonic() - t1) / len(J)
            if i % 20 == 0:
                meta["fd"] = fd_check(eng, Z[0], J[0])
            save["J"] = np.stack(J).astype(np.float16)
            sl = cm.slope(X[0, :ROWS, :U] * scale + base)                       # (8, 3)
            G = np.einsum("nrk,rk,rk->kn", J[0][:, :, :3], sl, scale[:, :3])     # (3, H*32) cm per unit noise
            v = np.stack([np.linalg.svd(G, full_matrices=False)[2][0], G[0] / np.linalg.norm(G[0])]).astype(np.float32)
            B = P.reshape(N_PUSH, -1)
            X2 = [B - (B @ u)[:, None] * u + c * u for u in v for c in CS]
            Y = eng.integrate(np.concatenate(X2).reshape(-1, H, D), 0)[:, :ROWS, :U]
            save.update(push=Y.reshape(2, len(CS), N_PUSH, ROWS, U), push_v=v, push_slope=(G @ v.T).T)
        np.savez_compressed(f, **save)
        f.with_suffix(".json").write_text(json.dumps(meta))
        if i % 10 == 0 or i == len(states) - 1:
            print(f"[variance_share] {a.model} {a.set} {i + 1}/{len(states)} {time.monotonic() - t0:.0f}s "
                  f"{ {k: v for k, v in meta.items() if k not in ('episode', 'task', 'src')} }", flush=True)
    print(f"===== COLLECT DONE {a.model} {a.set}", flush=True)


if __name__ == "__main__":
    main()
