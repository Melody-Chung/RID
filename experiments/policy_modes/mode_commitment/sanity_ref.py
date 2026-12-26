"""Follow-up sanity check: where does the batched engine disagree with OpenPI's own batch-1 sampler?

For each state: 64 noises through the engine; OpenPI's sample_actions (batch 1) for the first --n-ref of them;
also the engine run on the same noises in reversed batch order (pure floating-point sensitivity of this state,
no algorithmic difference). Reports max |diff| over executed rows 0-9 vs later rows, and the median over noises.

Usage: python -m experiments.policy_modes.mode_commitment.sanity_ref --model pi0_libero --states 337,495,0 --out X.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.policy_modes.mode_commitment.common import MODELS, R_EXEC, load_states


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=list(MODELS))
    p.add_argument("--states", required=True)
    p.add_argument("--n-ref", type=int, default=8)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if Path(a.out).exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    config, ckpt, data, U = MODELS[a.model]
    states = load_states(data)
    from experiments.policy_modes.mode_commitment.engine import Engine
    eng = Engine(config, ckpt, batch=64, K=10)
    H, D, K = eng.H, eng.D, 10
    res = {}
    for s in [int(x) for x in a.states.split(",")]:
        eng.set_obs(states[s]["obs"])
        rng = np.random.default_rng(100_000 * K + s)          # same noise stream as collect.py
        Z = rng.standard_normal((512, H, D)).astype(np.float32)[:64]
        xK = eng.trajectories(Z)[-1]
        xK_rev = eng.trajectories(Z[::-1].copy())[-1][::-1]
        ref = np.stack([eng.reference_sample(Z[i]) for i in range(a.n_ref)])
        d_ref = np.abs(ref[:, :, :U] - xK[:a.n_ref, :, :U])        # (n_ref, H, U)
        d_rev = np.abs(xK_rev[:, :, :U] - xK[:, :, :U])
        spread = float(np.median(np.abs(xK[:, :R_EXEC, :U] - np.median(xK[:, :R_EXEC, :U], 0))))
        r = dict(ref_max_exec=d_ref[:, :R_EXEC].max(axis=(1, 2)).tolist(),
                 ref_max_late=d_ref[:, R_EXEC:].max(axis=(1, 2)).tolist(),
                 rev_max_exec_median=float(np.median(d_rev[:, :R_EXEC].max(axis=(1, 2)))),
                 rev_max_exec_max=float(d_rev[:, :R_EXEC].max()),
                 sample_spread_exec_mad=spread)
        res[s] = r
        print(s, json.dumps(r), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
