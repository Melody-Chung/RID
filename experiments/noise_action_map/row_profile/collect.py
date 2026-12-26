"""row_profile collector: per chunk row h and action dim d, how uncertain is pi0, and how far does a
noise push move its action?

At every probed state (base-policy rollout, states ADVANCE steps apart), with no inversion:
  spread   std over S fresh noise samples of the decoded internal action    sigma[h, d]
  column   push noise dim d on ALL rows by +-eps around z_base               col_resp[eps, d_push, h, d]
  row      push noise dim d on ONE row h0 by +-row_eps                       row_resp[h0, d_push, h, d]
  scale    internal-action change per unit env-action change of dim d        a_int[d]
Central differences, internal (normalized) action space, first 7 dims. The rollout itself only
executes the base policy's own chunk, so no branches are simulated.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from rid.action_execution import ACTION_EXECUTION
from rid.pi0_libero import Pi0LiberoBackend
from rid.probe import Simulator, execute, policy_obs

ENV_DIM = 7


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sim-python", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--suite", default="libero_goal")
    p.add_argument("--task-id", type=int, default=0)
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--states-per-episode", type=int, default=4)
    p.add_argument("--max-states", type=int, default=32)
    p.add_argument("--max-t", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--advance-steps", type=int, default=40, help="rollout steps between probed states (<= H)")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--num-steps", type=int, default=10)
    p.add_argument("--samples", type=int, default=64, help="noise samples for the spread")
    p.add_argument("--eps", default="0.25,1,3", help="column push sizes (linearity check)")
    p.add_argument("--rows", default="0,4,9,19,34,49", help="rows for single-row pushes (temporal locality)")
    p.add_argument("--row-eps", type=float, default=1.0)
    args = p.parse_args(argv)
    args.eps_list = [float(e) for e in args.eps.split(",")]
    args.row_list = [int(r) for r in args.rows.split(",")]
    for name in ("episodes", "states_per_episode", "max_states", "max_t", "batch", "num_steps",
                 "samples", "advance_steps"):
        if getattr(args, name) < 1:
            p.error(f"--{name.replace('_', '-')} must be positive")
    if args.samples < 8:
        p.error("--samples must be >= 8 for a usable spread")
    if any(e <= 0 for e in args.eps_list) or args.row_eps <= 0:
        p.error("push sizes must be positive")
    return args


def push_batch(z, eps_list, rows, row_eps):
    """Noise inputs for the central differences: columns first, then single rows."""
    pushes = []
    for eps in eps_list:
        for d in range(ENV_DIM):
            for sign in (1.0, -1.0):
                delta = np.zeros_like(z)
                delta[:, d] = sign * eps
                pushes.append(z + delta)
    for h in rows:
        for d in range(ENV_DIM):
            for sign in (1.0, -1.0):
                delta = np.zeros_like(z)
                delta[h, d] = sign * row_eps
                pushes.append(z + delta)
    return np.stack(pushes)


def responses(decoded, eps_list, rows, row_eps):
    """Central differences: (E, d_push, H, 7) for columns and (R, d_push, H, 7) for rows."""
    n_col = len(eps_list) * ENV_DIM * 2
    H = decoded.shape[1]
    col = decoded[:n_col, :, :ENV_DIM].reshape(len(eps_list), ENV_DIM, 2, H, ENV_DIM)
    col = (col[:, :, 0] - col[:, :, 1]) / (2 * np.asarray(eps_list, np.float32)[:, None, None, None])
    row = decoded[n_col:, :, :ENV_DIM].reshape(len(rows), ENV_DIM, 2, H, ENV_DIM)
    row = (row[:, :, 0] - row[:, :, 1]) / (2 * row_eps)
    return col.astype(np.float32), row.astype(np.float32)


def internal_scale(backend, base_env, state, step=0.05):
    """d(internal action dim d) / d(env action dim d), averaged over rows (no clipping)."""
    ref = backend.to_internal(base_env, state)
    scale = np.zeros(ENV_DIM, np.float32)
    for d in range(ENV_DIM):
        edited = base_env.copy()
        edited[:, d] += step
        scale[d] = float(np.mean(backend.to_internal(edited, state)[:, d] - ref[:, d]) / step)
    return scale


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "gain.npz").exists():
        raise FileExistsError(f"Existing results: {out / 'gain.npz'}; use a new --out")
    env = Simulator(args, out)
    started = time.monotonic()
    rec = {k: [] for k in ("episode_seed", "t", "hand", "z_base", "base_internal", "sigma", "mean",
                           "samples", "col_resp", "row_resp", "a_int")}
    meta = dict(args={k: v for k, v in vars(args).items()}, task=env.info["name"], prompt=env.info["language"],
                action_execution=ACTION_EXECUTION, env_dim=ENV_DIM, completed=False)

    def save():
        arrays = {k: np.asarray(v) for k, v in rec.items()}
        np.savez_compressed(out / "gain.npz", meta_json=np.asarray(json.dumps(meta)), **arrays)

    try:
        backend = Pi0LiberoBackend(args.checkpoint, args.batch, args.num_steps)
        advance = min(args.advance_steps, backend.H)
        rows = [r for r in args.row_list if 0 <= r < backend.H]
        meta.update(H=backend.H, D=backend.internal_dim, advance_steps=advance, rows=rows,
                    eps=args.eps_list, row_eps=args.row_eps)
        count = 0
        for ep in range(args.episodes):
            if count >= args.max_states:
                break
            seed = args.seed + ep
            obs = env.call("episode", seed)
            if ep == 0:
                meta["branch_check"] = env.call("verify")   # as the probe does, so matched states stay identical
                backend.check_sampler(backend.context(policy_obs(obs, env.info["language"])))
            rng = np.random.default_rng(seed)
            t, taken = 0, 0
            while t < args.max_t and taken < args.states_per_episode and count < args.max_states:
                t0 = time.monotonic()
                ctx = backend.context(policy_obs(obs, env.info["language"]))
                z = backend.sample_noise(rng)[0]
                base_internal = backend.denoise(ctx, z[None])[0]
                base_env = backend.to_env(base_internal, ctx.state)
                # Separate RNG: the rollout's own noise sequence (and so its states) stays identical
                # to a probe with the same seeds and advance, which lets the analysis match states.
                spread_rng = np.random.default_rng([seed, t, 8])
                samples = backend.denoise(ctx, backend.sample_noise(spread_rng, args.samples))[:, :, :ENV_DIM]
                col, row = responses(backend.denoise(ctx, push_batch(z, args.eps_list, rows, args.row_eps)),
                                     args.eps_list, rows, args.row_eps)
                for key, value in dict(episode_seed=seed, t=t, hand=np.asarray(obs["robot0_eef_pos"]),
                                       z_base=z, base_internal=base_internal[:, :ENV_DIM],
                                       sigma=samples.std(axis=0), mean=samples.mean(axis=0),
                                       samples=samples.astype(np.float16), col_resp=col, row_resp=row,
                                       a_int=internal_scale(backend, base_env, ctx.state)).items():
                    rec[key].append(value)
                count, taken = count + 1, taken + 1
                meta.update(n_states=count, elapsed_s=time.monotonic() - started)
                save()
                print(f"[row_profile] {count}/{args.max_states} states; episode={seed}; t={t}; "
                      f"{time.monotonic() - t0:.1f}s", flush=True)
                obs, _ = execute(env, base_env[:advance])
                t += advance
                if env.check_success():
                    break
        if count == 0:
            raise RuntimeError("No states collected")
        meta.update(completed=True, elapsed_s=time.monotonic() - started)
        save()
    finally:
        env.close()
    print(f"[row_profile] finished: {out / 'gain.npz'}")


if __name__ == "__main__":
    main()
