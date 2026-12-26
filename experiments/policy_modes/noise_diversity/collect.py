"""noise_diversity S2: decode K shared noises per DROID state with pi0-DROID / pi0.5-DROID, plus a noise->action Jacobian.

Usage: python -m experiments.policy_modes.noise_diversity.collect --config pi0_droid \
          --checkpoint .local/cache/openpi/openpi-assets/checkpoints/pi0_droid --frames runs/policy_modes/noise_diversity/finetuned/frames.npz --out runs/policy_modes/noise_diversity/finetuned
Output <out>/<config>.npz:
  z (N, K, H, 32) f16, act_env (N, K, H, 8) unnormalized (7 joint velocities + gripper position),
  act_int (N, K, H, 8) normalized model space, J (NJ, 2, 80, 10, 8) d act_int[rows 0-9, dims 0-7] / d z[rows 0-9, dims 0-7]
  for h in (0.5, 2.0), j_idx, sanity (determinism, cos of pi0's first action with the logged joint velocity).
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

R_IN, D_IN, R_OUT, D_OUT = 10, 8, 10, 8
STEPS = (0.5, 2.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--frames", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--k", type=int, default=64)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--n-jac", type=int, default=60)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--name", default="", help="output file name (default: the config name); noise_diversity (base model) uses pi05_base")
    a = p.parse_args()
    name = a.name or a.config
    import jax
    import jax.numpy as jnp
    from openpi.models import model as _model
    from openpi.policies import policy_config
    from openpi.training import config as _config

    cfg = _config.get_config(a.config)
    policy = policy_config.create_trained_policy(cfg, a.checkpoint)
    H, ADIM = cfg.model.action_horizon, cfg.model.action_dim
    F = np.load(a.frames)
    N = len(F["t"]) if not a.limit else min(a.limit, len(F["t"]))
    B = a.batch
    rng_key = jax.random.key(0)
    print(f"[noise_diversity] {a.config}: H={H} action_dim={ADIM} states={N} K={a.k} batch={B}", flush=True)

    def inputs_of(i):
        obs = {"observation/exterior_image_1_left": F["front"][i], "observation/wrist_image_left": F["wrist"][i],
               "observation/joint_position": F["joint"][i].astype(np.float32),
               "observation/gripper_position": F["gripper"][i].astype(np.float32), "prompt": str(F["prompt"][i])}
        return policy._input_transform(obs)

    def decode(inp, Z):
        """Z (n, H, ADIM) -> internal actions (n, H, ADIM), batches of exactly B (padded)."""
        out = []
        for s in range(0, len(Z), B):
            z = Z[s:s + B]
            n = len(z)
            if n < B:
                z = np.concatenate([z, np.repeat(z[-1:], B - n, 0)])
            batch = jax.tree.map(lambda x: jnp.broadcast_to(jnp.asarray(x)[None], (B,) + np.shape(x)), inp)
            obs = _model.Observation.from_dict(batch)
            act = policy._sample_actions(rng_key, obs, noise=jnp.asarray(z, jnp.float32))
            out.append(np.asarray(act, np.float32)[:n])
        return np.concatenate(out)

    def to_env(inp, X):
        return np.stack([policy._output_transform({"state": np.asarray(inp["state"]), "actions": x})["actions"] for x in X])

    rng = np.random.default_rng(0)
    Zs, AE, AI = [], [], []
    j_idx = np.linspace(0, N - 1, min(a.n_jac, N)).round().astype(int)
    J = np.zeros((len(j_idx), len(STEPS), R_IN * D_IN, R_OUT, D_OUT), np.float32)
    sanity = dict(det_max=None, first_action_cos=[])
    t0 = time.monotonic()
    for i in range(N):
        inp = inputs_of(i)
        Z = rng.standard_normal((a.k, H, ADIM)).astype(np.float32)
        X = decode(inp, Z)
        if i == 0:
            sanity["det_max"] = float(np.abs(decode(inp, Z[:B]) - X[:B]).max())
        E = to_env(inp, X)
        Zs.append(Z.astype(np.float16)); AE.append(E.astype(np.float32)); AI.append(X[..., :8].astype(np.float32))
        m, lg = E[:, 0, :7].mean(0), F["logged_jv"][i][0]
        sanity["first_action_cos"].append(float(m @ lg / (np.linalg.norm(m) * np.linalg.norm(lg) + 1e-9)))
        if i in j_idx:
            ji = int(np.flatnonzero(j_idx == i)[0])
            z0 = Z[0]
            rows = [z0]
            for h in STEPS:
                for r in range(R_IN):
                    for d in range(D_IN):
                        z = z0.copy()
                        z[r, d] += h
                        rows.append(z)
            XJ = decode(inp, np.stack(rows))[:, :R_OUT, :D_OUT]
            n = R_IN * D_IN
            for k, h in enumerate(STEPS):
                J[ji, k] = (XJ[1 + k * n:1 + (k + 1) * n] - XJ[0][None]) / h
        if i % 10 == 0 or i == N - 1:
            print(f"[noise_diversity] {a.config} {i + 1}/{N} {time.monotonic() - t0:.0f}s median first-action cos "
                  f"{np.median(sanity['first_action_cos']):+.2f}", flush=True)
    out = Path(a.out)
    np.savez_compressed(out / f"{name}.npz", z=np.stack(Zs), act_env=np.stack(AE), act_int=np.stack(AI), J=J,
                        j_idx=j_idx, H=H)
    sanity["first_action_cos_median"] = float(np.median(sanity["first_action_cos"]))
    json.dump(dict(config=a.config, name=name, checkpoint=a.checkpoint, H=H, N=N, K=a.k, elapsed_s=time.monotonic() - t0,
                   det_max=sanity["det_max"], first_action_cos_median=sanity["first_action_cos_median"]),
              open(out / f"{name}_sanity.json", "w"), indent=2)
    print(f"[noise_diversity] DONE {a.config} det_max={sanity['det_max']} cos={sanity['first_action_cos_median']:+.2f}", flush=True)


if __name__ == "__main__":
    main()
