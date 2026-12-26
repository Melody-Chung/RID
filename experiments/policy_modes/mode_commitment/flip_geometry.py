"""mode_commitment revision R4 (CPU): is the small flip susceptibility chi(k) just linear geometry?

For each state with E2 data and each k: fit the standardized L2 logistic probe on samples 0..383 (bases are 384..511),
take each base's signed distance to the probe hyperplane in standardized units, m = (w.x + b)/|w|, and predict
chi_hat = Phi(-|m| / eps) for an isotropic perturbation eps * N(0, I) in standardized coordinates (E2 scales its
perturbation by the per-entry std across samples, which is the standardization). Compare with measured chi per base.

Usage: python -m experiments.policy_modes.mode_commitment.flip_geometry --models pi05_droid,pi0_droid,pi0_libero --split dev
"""
import argparse
import glob
import json
from math import erf, sqrt

import numpy as np

from experiments.policy_modes.mode_commitment.common import ROOT, logreg, standardize_fit

N_FIT = 384


def Phi(x):
    return 0.5 * (1 + np.vectorize(erf)(x / sqrt(2)))


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def run(model, split, ks=(0, 3, 5, 7)):
    recs = []
    for f in sorted(glob.glob(str(ROOT / f"runs/policy_modes/mode_commitment/{model}/{split}/s*.json"))):
        m = json.load(open(f))
        z = np.load(f.replace(".json", ".npz"))
        if "chi" not in z.files:
            continue
        grp = "choice" if m["choice"] else "rare" if m["rare"] else "ctrl"
        xe, lab, chi = z["xe"], z["lab"].astype(float), z["chi"]
        eps = z["chi_eps"]
        bases = z["chi_bases"]
        if lab[:N_FIT].min() == lab[:N_FIT].max():
            continue
        for k in ks:
            X = xe[k].astype(np.float64)
            mu, sd = standardize_fit(X[:N_FIT])
            w, b = logreg((X[:N_FIT] - mu) / sd, lab[:N_FIT])
            mb = (((X[bases] - mu) / sd) @ w + b) / (np.linalg.norm(w) + 1e-12)
            for ei, e in enumerate(eps):
                c = chi[ei, k]
                ok = ~np.isnan(c)
                for bi in np.where(ok)[0]:
                    recs.append(dict(state=m["state"], group=grp, k=k, eps=float(e), m=float(mb[bi]),
                                     chi=float(c[bi]), chi_hat=float(Phi(-abs(mb[bi]) / e))))
    return recs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="pi05_droid,pi0_droid,pi0_libero")
    p.add_argument("--split", default="dev")
    a = p.parse_args()
    out = {}
    for model in a.models.split(","):
        R = run(model, a.split)
        res = {}
        for k in (0, 3, 5, 7):
            for e in (0.1, 0.25, 0.5):
                S = [r for r in R if r["k"] == k and abs(r["eps"] - e) < 1e-6]
                if len(S) < 10:
                    continue
                c, ch = np.array([r["chi"] for r in S]), np.array([r["chi_hat"] for r in S])
                res[f"k{k}_eps{e}"] = dict(n_bases=len(S), n_states=len({r["state"] for r in S}),
                                           spearman=spearman(c, ch), chi_median=float(np.median(c)),
                                           chi_hat_median=float(np.median(ch)), chi_mean=float(c.mean()),
                                           chi_hat_mean=float(ch.mean()),
                                           abs_m_median=float(np.median([abs(r["m"]) for r in S])))
        out[model] = res
        for key, v in res.items():
            if "eps0.25" in key:
                print(model, key, json.dumps({kk: round(vv, 3) if isinstance(vv, float) else vv for kk, vv in v.items()}))
        np.savez_compressed(ROOT / f"runs/policy_modes/mode_commitment/{model}/r4_{a.split}.npz",
                            **{kk: np.array([r[kk] for r in R]) for kk in ("state", "k", "eps", "m", "chi", "chi_hat")})
    dst = ROOT / f"results/policy_modes/mode_commitment/rev/r4_{a.split}.json"
    if dst.exists():
        raise SystemExit(f"refusing to overwrite {dst}")
    json.dump(out, open(dst, "w"), indent=1)


if __name__ == "__main__":
    main()
