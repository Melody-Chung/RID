"""avoiding_pi05 (inversion), post hoc check (not in DESIGN.md): does the noise carry the side only where the policy itself still goes both ways?
At every state: share p of the 128 ordinary noises that go right (sign of the chunk's x motion). Two-sided = 0.15 <= p <= 0.85.
    python -m experiments.multimodal_policies.avoiding_pi05.check_modes runs/multimodal_policies/avoiding_pi05/inversion/full [out.json]"""
import json
import sys
from pathlib import Path

import numpy as np

from experiments.multimodal_policies.avoiding_pi05.analyze_inversion import MAX_ERR, POL, auc


def main():
    R = {}
    for pol, names in POL.items():
        rs = []
        for nm in names:
            f = Path(sys.argv[1]) / f"{nm}.npz"
            if not f.exists():
                continue
            d = np.load(f)
            row, y, ok = d["row"], d["right"].astype(bool), d["err_demo"] < MAX_ERR
            mv = lambda x: ((x[..., 0] - d["zero"][0]) * d["cm_per_unit"][0]).sum(-1)
            ms, N = mv(d["x_samp"]), d["noise"].reshape(128, -1).astype(float)
            p, Z = (ms > 0).mean(1), d["z_demo"].reshape(len(row), -1).astype(float)
            two = (p >= .15) & (p <= .85)
            way = np.where(y, p, 1 - p)                               # how often the policy goes the demonstrated way by itself
            # own direction at every state = cov(noise, x motion) of the ordinary noises, no demo used; does the demo's noise lie on its side?
            w = np.einsum("nk,kd->nd", ms - ms.mean(1, keepdims=True), N - N.mean(0))
            w /= np.linalg.norm(w, axis=1, keepdims=True)
            own = (Z * w).sum(1)
            c = w @ w.T
            far = [np.median(c[np.ix_(two & (row == i), two & (row == j))]) for i, j in ((0, 1), (0, 2), (1, 2))]
            r = dict(two_sided=[float(two[row == k].mean()) for k in range(3)], way=[float(np.median(way[row == k])) for k in range(3)],
                     auc_own_two=[auc(own[ok & two & (row == k)], y[ok & two & (row == k)]) for k in range(3)], n_two=[int((ok & two & (row == k)).sum()) for k in range(3)],
                     auc_own_one=[auc(own[ok & ~two & (row == k)], y[ok & ~two & (row == k)]) for k in range(3)], cos_own_rows=[float(x) for x in far],
                     cos_within=[float(np.median(c[np.ix_(two & (row == k), two & (row == k))])) for k in range(3)])
            rs.append(r)
        if rs:
            R[pol] = {q: np.round(np.nanmean([x[q] for x in rs], 0), 2).tolist() for q in rs[0]}
            print(pol, json.dumps(R[pol]))
    if len(sys.argv) > 2:
        json.dump(R, open(sys.argv[2], "w"), indent=1)


if __name__ == "__main__":
    main()
