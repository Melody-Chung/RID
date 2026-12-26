"""pusht diagnostic: does the policy ignore the noise because it memorised one chunk per observation?
Error to the recorded chunk and spread over 32 noises, on training windows and on held-out windows (px, first 8 targets)."""

import json
import sys

import numpy as np

from experiments.multimodal_policies.pusht.data import load_demos, split, training_set, windows
from experiments.multimodal_policies.pusht.policy import Policy
from experiments.multimodal_policies.pusht.rollout import noise


def measure(pol, O, Y, n=400, K=32):
    i = np.random.default_rng(0).choice(len(O), n, replace=False)
    Z = noise(np.arange(n * K), 7)[:, 0]
    X = pol(np.repeat(O[i], K, 0), Z).reshape(n, K, 16, 2)[:, :, :8]
    T = (Y[i, :8].astype(float) + 1) * 256
    rms = lambda v: np.sqrt((v ** 2).sum(-1).mean(-1))
    return dict(error=float(np.median(rms(X.mean(1) - T))), spread=float(np.median(np.sqrt(X.var(1, ddof=1).sum(-1).mean(-1)))))


def main():
    demos = load_demos()
    tr, held = split(len(demos))
    for path in sys.argv[1:]:
        pol = Policy(path)
        data = next(g for g in ("one-side", "both", "human") if f"_{g}_" in pol.name)
        r = dict(name=pol.name, train=measure(pol, *windows(training_set(data, demos, tr))), held=measure(pol, *windows(training_set(data, demos, held))))
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
