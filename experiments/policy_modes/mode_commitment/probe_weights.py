"""mode_commitment revision R1 (CPU): where does the k=0 linear probe put its weight, split by mode kind (gripper / motion)?
Also AUC(k=0) and E3 probe-push results by kind. Usage: python -m experiments.policy_modes.mode_commitment.probe_weights --model pi05_droid --split dev"""
import argparse, glob, json
import numpy as np
from experiments.policy_modes.mode_commitment.common import ROOT, R_EXEC, logreg, standardize_fit, cv_auc, boot_ci


def main():
    p = argparse.ArgumentParser(); p.add_argument("--model", default="pi05_droid"); p.add_argument("--split", default="dev")
    a = p.parse_args()
    rows = []
    for f in sorted(glob.glob(str(ROOT / f"runs/policy_modes/mode_commitment/{a.model}/{a.split}/s*.json"))):
        m = json.load(open(f))
        if not (m["choice"] or m["rare"] or m["ctrl"]):
            continue
        z = np.load(f.replace(".json", ".npz"))
        x0, lab = z["xe"][0].astype(np.float64), z["lab"].astype(int)
        U = x0.shape[1] // R_EXEC
        mu, sd = standardize_fit(x0)
        w, _ = logreg((x0 - mu) / sd, lab.astype(float))
        W = w.reshape(R_EXEC, U) ** 2
        dim = W.sum(0) / W.sum()
        # AUC using only the gripper noise column (rows 0-9) vs all 80 entries
        gcol = x0.reshape(-1, R_EXEC, U)[:, :, U - 1]
        r = dict(state=m["state"], kind=m["kind"], group="choice" if m["choice"] else "rare" if m["rare"] else "ctrl",
                 grip_share=float(dim[-1]), top_dim=int(dim.argmax()), top_share=float(dim.max()),
                 rows07=float(W[:8].sum() / W.sum()), auc_all=cv_auc(x0, lab), auc_gripcol=cv_auc(gcol, lab))
        if "S_success" in z.files:
            S = z["S_success"][:, 0, 0]  # probe arm, k=0
            r["flip0"] = float(S[:, :6].any(1).mean())
            im = z["S_in_mode"][:, 0, 0]
            first = np.where(S.any(1), S.argmax(1), -1)
            r["in_mode0"] = float(np.nanmedian([im[i, j] for i, j in enumerate(first) if j >= 0])) if (first >= 0).any() else np.nan
            r["c5_in_mode"] = float(np.nanmedian(z["C5_in_mode"]))
        rows.append(r)
    out = {}
    for kind in ("gripper", "motion"):
        for grp in ("choice", "rare", "ctrl"):
            R = [r for r in rows if r["kind"] == kind and r["group"] == grp]
            if not R:
                continue
            key = f"{kind}/{grp}"
            out[key] = dict(n=len(R), grip_share=boot_ci([r["grip_share"] for r in R]), rows07=boot_ci([r["rows07"] for r in R]),
                            top_share=boot_ci([r["top_share"] for r in R]), auc_all=boot_ci([r["auc_all"] for r in R]),
                            auc_gripcol=boot_ci([r["auc_gripcol"] for r in R]),
                            top_dim_counts=np.bincount([r["top_dim"] for r in R], minlength=8).tolist())
            if "flip0" in R[0]:
                out[key].update(flip0=boot_ci([r["flip0"] for r in R]), in_mode0=boot_ci([r["in_mode0"] for r in R]),
                                c5_in_mode=boot_ci([r["c5_in_mode"] for r in R]))
    json.dump(dict(model=a.model, split=a.split, groups=out, rows=rows), open(ROOT / f"results/policy_modes/mode_commitment/rev/r1_{a.model}_{a.split}.json", "w"), indent=1)
    for k, v in out.items():
        print(k, {kk: (np.round(vv, 2).tolist() if isinstance(vv, (tuple, list)) else vv) for kk, vv in v.items()})


if __name__ == "__main__":
    main()
