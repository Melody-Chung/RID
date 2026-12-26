"""avoiding_pi05 step 3 (GPU): at saved closed-loop states, decode many noises open-loop. Is the next move (which side of the
coming obstacle) spread over the noise, and is the spread two-sided (a choice) or one blob?

    python -m experiments.multimodal_policies.avoiding_pi05.openloop --checkpoint ... --obs runs/multimodal_policies/avoiding_pi05/routes/fixed50/obs.npz \
        --out runs/multimodal_policies/avoiding_pi05/routes/openloop --noises 128 [same variant flags as the rollout]
Output <out>/openloop.npz: actions (S, N, H, 2), state (S, 4), episode, t, plus determinism in sanity.json.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--obs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--noises", type=int, default=128)
    p.add_argument("--episodes", default="0,1", help="saved episodes whose re-plan states are decoded")
    p.add_argument("--prompt", default="avoid the obstacles and reach the goal")
    p.add_argument("--horizon", type=int, default=10)
    p.add_argument("--no-discrete-state", action="store_true")
    p.add_argument("--wrist", default="zeros")
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "openloop.npz").exists():
        raise SystemExit(f"{out}/openloop.npz exists; use a new --out")
    from experiments.multimodal_policies.avoiding_pi05.policy import load
    pol, _ = load(a.checkpoint, a.horizon, not a.no_discrete_state, a.wrist)
    d = np.load(a.obs)
    eps = [int(x) for x in a.episodes.split(",")]
    idx = [i for i in range(len(d["t"])) if int(d["episode"][i]) in eps]
    rng = np.random.default_rng(12345)
    Z = rng.standard_normal((a.noises, a.horizon, 32)).astype(np.float32)   # the same noises at every state
    acts, t0, det = [], time.monotonic(), None
    for n, i in enumerate(idx):
        obs = {"observation/image": d["image"][i], "observation/state": d["state"][i], "prompt": a.prompt}
        A = np.stack([pol.infer(obs, noise=z)["actions"] for z in Z])
        if det is None:
            det = float(np.abs(pol.infer(obs, noise=Z[0])["actions"] - A[0]).max())
        acts.append(A.astype(np.float32))
        if n % 10 == 0:
            print(f"[avoiding_pi05] {n + 1}/{len(idx)} {time.monotonic() - t0:.0f}s", flush=True)
    np.savez_compressed(out / "openloop.npz", actions=np.stack(acts), state=d["state"][idx], episode=d["episode"][idx],
                        t=d["t"][idx], noise=Z)
    json.dump(dict(determinism=det, states=len(idx), noises=a.noises, elapsed_s=time.monotonic() - t0),
              open(out / "sanity.json", "w"), indent=1)
    print(f"[avoiding_pi05] DONE determinism {det}", flush=True)


if __name__ == "__main__":
    main()
