"""mode_commitment revisions R2 / R3 summary (CPU) + figure F8.
R2  C7 naive@k: action-space mode difference written into x_k (k = 0, 3, 5), c in {0.25 ... 3}.
R3  T-xfer@0: gripper direction pooled from other dev states, zero per-state discovery; success vs NFE against best-of-N.
Usage: python -m experiments.policy_modes.mode_commitment.analyze_revisions --split dev
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from experiments.policy_modes.mode_commitment.common import ROOT, boot_ci

NAMES = {"pi05_droid": "pi0.5-DROID", "pi0_droid": "pi0-DROID"}
C = {"probe": "#257de0", "naive": "#00b894", "xfer": "#6a4ce2", "resid": "#ec4647", "bon": "#f2a600"}
INK, INK2 = "#191919", "#666666"


def first_val(S, M):
    f = np.where(S.any(1), S.argmax(1), -1)
    return np.array([M[i, j] if j >= 0 else np.nan for i, j in enumerate(f)]), f


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="dev")
    a = p.parse_args()
    out = {}
    curves = {}
    for model in NAMES:
        files = sorted(glob.glob(str(ROOT / f"runs/policy_modes/mode_commitment/{model}/{a.split}_rev/s*.npz")))
        if not files:
            continue
        rows, xrows = [], []
        for f in files:
            r = np.load(f)
            m = np.load(str(ROOT / f"runs/policy_modes/mode_commitment/{model}/{a.split}/{Path(f).name}"))
            cs = r["cs"]
            row = dict(kind=str(r["kind"]))
            for k in (0, 3, 5):
                S = r[f"C7_k{k}_success"]
                im, fi = first_val(S, r[f"C7_k{k}_in_mode"])
                jr, _ = first_val(S, r[f"C7_k{k}_jerk"])
                row[f"c7_{k}_flip_c1"] = float(S[:, cs <= 1.0].any(1).mean())
                row[f"c7_{k}_flip_any"] = float(S.any(1).mean())
                row[f"c7_{k}_minc"] = float(np.nanmedian(np.where(fi >= 0, cs[np.maximum(fi, 0)], np.nan))) if (fi >= 0).any() else np.nan
                row[f"c7_{k}_in_mode"] = float(np.nanmedian(im)) if np.isfinite(im).any() else np.nan
                row[f"c7_{k}_jerk"] = float(np.nanmedian(jr)) if np.isfinite(jr).any() else np.nan
            # main-collection references: probe push at k=0 and the action residual
            Sp = m["S_success"][:, 0, 0]
            imp, _ = first_val(Sp, m["S_in_mode"][:, 0, 0])
            jp, _ = first_val(Sp, m["S_jerk"][:, 0, 0])
            row.update(probe_flip=float(Sp[:, m["alphas"] <= 4].any(1).mean()), probe_in_mode=float(np.nanmedian(imp)),
                       probe_jerk=float(np.nanmedian(jp)), resid_flip=float(m["C5_success"].mean()),
                       resid_in_mode=float(np.nanmedian(m["C5_in_mode"])), resid_jerk=float(np.nanmedian(m["C5_jerk"])))
            rows.append(row)
            if "X0_success" in r.files:
                S, al = r["X0_success"], r["alphas"]
                imx, fx = first_val(S, r["X0_in_mode"])
                jx, _ = first_val(S, r["X0_jerk"])
                lab = m["lab"]
                p_t = np.array([(lab == t).mean() for t in 1 - m["src"]])
                xrows.append(dict(flip4=float(S[:, al <= 4].any(1).mean()), flip_any=float(S.any(1).mean()),
                                  in_mode=float(np.nanmedian(imx)) if np.isfinite(imx).any() else np.nan,
                                  jerk=float(np.nanmedian(jx)) if np.isfinite(jx).any() else np.nan,
                                  nfe=np.where(fx >= 0, 10 * (fx + 1), np.inf), p_t=p_t))
        R = dict(n_states=len(rows))
        for key in rows[0]:
            if key != "kind":
                R[key] = boot_ci([r[key] for r in rows])
        if xrows:
            R["xfer"] = dict(n_states=len(xrows), **{k: boot_ci([x[k] for x in xrows]) for k in ("flip4", "flip_any", "in_mode", "jerk")})
            budgets = np.array([10, 20, 40, 80, 160, 320, 640])
            nfe = np.concatenate([x["nfe"] for x in xrows])
            pt = np.concatenate([x["p_t"] for x in xrows])
            cv = {}
            for lo, hi in ((0, .05), (.05, .2), (.2, 1.01)):
                sel = (pt >= lo) & (pt < hi)
                if sel.sum():
                    cv[f"{lo:.2f}-{hi:.2f}"] = dict(n=int(sel.sum()), budgets=budgets.tolist(),
                                                     xfer=(nfe[sel][:, None] <= budgets[None]).mean(0).tolist(),
                                                     bon=(1 - (1 - pt[sel][:, None]) ** (budgets[None] // 10)).mean(0).tolist())
            R["xfer"]["curves"] = cv
            curves[model] = cv
        out[model] = R
    o = ROOT / "results/policy_modes/mode_commitment/rev"
    o.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(o / f"r23_{a.split}.json", "w"), indent=1, default=float)
    for mdl, R in out.items():
        print(mdl, json.dumps({k: (np.round(v, 2).tolist() if isinstance(v, (list, tuple)) else v)
                               for k, v in R.items() if k != "xfer"}))
        if "xfer" in R:
            print("  xfer", {k: v for k, v in R["xfer"].items() if k != "curves"})
            for b, v in R["xfer"]["curves"].items():
                print("   ", b, v["n"], "xfer", np.round(v["xfer"], 2).tolist(), "bon", np.round(v["bon"], 2).tolist())
    figure(out, a.split)


def figure(out, split):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    models = list(out)
    fig, ax = plt.subplots(len(models), 2, figsize=(11, 3.9 * len(models)), squeeze=False)
    for i, m in enumerate(models):
        R = out[m]
        a_ = ax[i, 0]
        pts = [("probe push @ k=0 (fit on 384 samples)", "probe", R["probe_in_mode"][0], R["probe_flip"][0]),
               ("naive push @ k=0: Δaction written into z (c ≤ 1)", "naive", R["c7_0_in_mode"][0], R["c7_0_flip_c1"][0]),
               ("action residual (C5)", "resid", R["resid_in_mode"][0], R["resid_flip"][0])]
        if "xfer" in R:
            pts.append((f"pooled gripper direction @ k=0, no discovery (n={R['xfer']['n_states']})", "xfer",
                        R["xfer"]["in_mode"][0], R["xfer"]["flip4"][0]))
        for nm, key, x, y in pts:
            a_.scatter([x], [y], s=70, color=C[key], edgecolors="white", linewidths=1.5, zorder=3, label=nm)
        for k, mk in ((3, "s"), (5, "^")):
            a_.scatter([R[f"c7_{k}_in_mode"][0]], [R[f"c7_{k}_flip_c1"][0]], s=40, marker=mk, color=C["naive"], alpha=0.6,
                       zorder=3, label=f"naive push @ k={k}")
        a_.axvline(1.0, color="#bbbbbb", lw=0.8)
        a_.set_xlabel("output OOD cost (Mahalanobis to target mode / natural; 1 = natural)")
        a_.set_ylabel("flip success")
        a_.set_ylim(-0.02, 1.05)
        a_.legend(frameon=False, fontsize=7, loc="lower left")
        a_.set_title(f"F8a  {NAMES[m]} (n={R['n_states']} steer states): which push lands on a natural sample?",
                     loc="left", fontsize=9.5, color=INK)
        a_ = ax[i, 1]
        cv = R.get("xfer", {}).get("curves", {})
        sty = {"0.00-0.05": "-", "0.05-0.20": "--", "0.20-1.01": ":"}
        for b, v in cv.items():
            lo, hi = b.split("-")
            lbl = f"p_B {float(lo):.0%}–{min(float(hi), 1):.0%} (n={v['n']})"
            a_.plot(v["budgets"], v["xfer"], sty[b], color=C["xfer"], lw=2, marker="o", ms=3, label=f"pooled direction, {lbl}")
            a_.plot(v["budgets"], v["bon"], sty[b], color=C["bon"], lw=2, marker="o", ms=3, label=f"best-of-N, {lbl}")
        a_.set_xscale("log")
        a_.set_ylim(-0.02, 1.02)
        a_.set_xlabel("network evaluations (NFE)")
        a_.set_ylabel("P(output in target gripper mode)")
        a_.legend(frameon=False, fontsize=6.5, loc="lower right")
        a_.set_title(f"F8b  {NAMES[m]}: zero-discovery steering vs best-of-N (gripper modes)", loc="left", fontsize=9.5, color=INK)
        for a__ in ax[i]:
            for sp in ("top", "right"):
                a__.spines[sp].set_visible(False)
            a__.grid(color="#eeeeee")
    fig.tight_layout()
    figs = ROOT / "results/policy_modes/mode_commitment/figs"
    fig.savefig(figs / f"F8_revisions_{split}.png", dpi=150, bbox_inches="tight")
    fig.savefig(figs / f"F8_revisions_{split}.pdf", bbox_inches="tight")


if __name__ == "__main__":
    main()
