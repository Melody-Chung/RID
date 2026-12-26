"""frs_vs_residual stage 2 learners (CPU): per task, kernel-form ridge regression from phi to the executed noise (dsbc) or to the
executed residual (rbc dims 0-5, rbc_tr dims 0-2), trained on successful frs_rec episodes only. Regularisation chosen by
5-fold cross-validation grouped by episode. Same features, data and model class for every learner.

    python -m experiments.mapper_vs_frs.frs_vs_residual.train_distill --data runs/mapper_vs_frs/frs_vs_residual/s2data --out runs/mapper_vs_frs/frs_vs_residual/learners
"""

import argparse
import json
from pathlib import Path

import numpy as np

ALPHAS = np.logspace(-1, 4, 11)


def load_task(tdir, use_all=False, source="frs_rec"):
    succ = {}
    for line in open(tdir / "episodes.jsonl"):
        r = json.loads(line)
        if r["arm"] == source:
            succ[r["seed"]] = bool(r["success"])
    parts = [dict(np.load(f)) for f in sorted(tdir.glob(f"rec_{source}_*.npz"))]
    if not parts:
        return None, succ
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    keep = np.array([use_all or succ.get(int(s), False) for s in d["seed"]])
    return {k: v[keep] for k, v in d.items()}, succ


def fit(X, Y, alpha):
    """kernel ridge on standardised X, centred Y: returns W (d, m), b (m,)"""
    b = Y.mean(0)
    K = X @ X.T
    A = np.linalg.solve(K + alpha * np.eye(len(X)), Y - b)
    return X.T @ A, b


def cv(X, Y, groups, alphas):
    ug = np.unique(groups)
    folds = np.array_split(np.random.default_rng(0).permutation(ug), min(5, len(ug)))
    err = np.zeros(len(alphas))
    oof = {a: np.zeros_like(Y) for a in range(len(alphas))}
    for f in folds:
        te = np.isin(groups, f)
        tr = ~te
        if tr.sum() < 5:
            continue
        for j, al in enumerate(alphas):
            W, b = fit(X[tr], Y[tr], al)
            P = X[te] @ W + b
            oof[j][te] = P
            err[j] += ((P - Y[te]) ** 2).sum()
    j = int(np.argmin(err))
    r2 = 1 - err[j] / ((Y - Y.mean(0)) ** 2).sum()
    return alphas[j], float(r2), oof[j]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--all", action="store_true", help="smoke only: train on every episode, successful or not")
    p.add_argument("--source", default="frs_rec", choices=("frs_rec", "frs_paper_rec", "map_rec", "map_lam_rec"),
                   help="data arm; frs_rec -> dsbc, rbc, rbc_tr; frs_paper_rec -> dsbc_paper; map_rec -> dsbc_map, rbc_map")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for tdir in sorted(Path(a.data).glob("libero_90_*")):
        task = int(tdir.name.split("_")[-1])
        d, succ = load_task(tdir, a.all, a.source)
        n_succ = len(succ) if a.all else sum(succ.values())
        if d is None or n_succ < 3:
            report[task] = dict(successful_episodes=n_succ, trained=False)
            print(f"task {task}: {n_succ} successful FRS episodes, not trained")
            continue
        phi = d["phi"].astype(np.float64)
        mu, sd = phi.mean(0), phi.std(0) + 1e-6
        X = (phi - mu) / sd
        X /= np.sqrt(X.shape[1])
        groups = d["seed"]
        H = d["z"].shape[1]
        if a.source == "frs_rec":
            targets = dict(dsbc=d["z"].reshape(len(X), -1),
                           rbc=(d["a"] - d["a0"])[:, :, :6].reshape(len(X), -1),
                           rbc_tr=(d["a"] - d["a0"])[:, :, :3].reshape(len(X), -1))
        elif a.source == "frs_paper_rec":
            targets = dict(dsbc_paper=d["z"].mean(1))                  # chunk-averaged noise (FRS App. C.4-C.5)
        else:
            targets = dict(dsbc_map=d["push"], rbc_map=(d["a"] - d["a0"])[:, :, :6].reshape(len(X), -1))
        shapes = dict(dsbc=(H, 7), rbc=(H, 6), rbc_tr=(H, 3), dsbc_paper=(7,), dsbc_map=(3,), rbc_map=(H, 6))
        rep = dict(successful_episodes=n_succ, chunks=int(len(X)), steered_frac=float(d["steer"].mean()), trained=True)
        for name, Y in targets.items():
            Y = Y.astype(np.float64)
            alpha, r2, oof = cv(X, Y, groups, ALPHAS)
            W, b = fit(X, Y, alpha)
            extra = {}
            if name in ("dsbc", "dsbc_paper"):
                rs = (Y - oof).reshape((-1,) + shapes[name]).std(0)
                extra["resid_sd"] = np.clip(rs, 0.05, 1.0).astype(np.float32)
                rep[f"{name}_mean_typ"] = float((((X @ W + b).reshape((-1,) + shapes[name])) ** 2).mean())
                rep[f"{name}_resid_sd_median"] = float(np.median(rs))
            if name == "dsbc_map":
                rep["dsbc_map_push_abs"] = float(np.abs(Y).mean())
            # fold the 1/sqrt(d) scaling into W so Learner uses (phi - mu) / sd
            np.savez(out / f"{task}_{name}.npz", mu=mu.astype(np.float32), sd=sd.astype(np.float32),
                     W=(W / np.sqrt(phi.shape[1])).astype(np.float32), b=b.astype(np.float32),
                     shape=np.array(shapes[name]), **extra)
            rep[f"{name}_alpha"] = float(alpha)
            rep[f"{name}_cv_r2"] = r2
            if name.startswith("rbc"):
                rep[f"{name}_target_abs"] = float(np.abs(Y).mean())
        report[task] = rep
        print(f"task {task}: {json.dumps(rep)}")
    (out / "train_report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
