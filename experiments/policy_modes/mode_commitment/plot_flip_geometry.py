"""Figure F9 for revision R4: measured flip susceptibility vs distance to the probe hyperplane, with the linear
prediction Phi(-|m|/eps). Usage: python -m experiments.policy_modes.mode_commitment.plot_flip_geometry --split dev"""
import argparse
from math import erf, sqrt

import numpy as np

from experiments.policy_modes.mode_commitment.analyze import COL, INK2, save
from experiments.policy_modes.mode_commitment.common import ROOT


def main():
    NAMES = {"pi05_droid": "pi0.5-DROID", "pi0_droid": "pi0-DROID", "pi0_libero": "pi0-LIBERO"}
    p = argparse.ArgumentParser(); p.add_argument("--split", default="dev"); a = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    edges = np.array([0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.5, 6])
    mid = 0.5 * (edges[1:] + edges[:-1])
    xs = np.linspace(0, 3, 200)
    for i, e in enumerate((0.1, 0.25, 0.5)):
        A = ax[i]
        A.plot(xs, [0.5 * (1 + erf(-x / e / sqrt(2))) for x in xs], color="#191919", lw=1.5,
               label="linear prediction Φ(−|m|/ε)")
        for m in ("pi05_droid", "pi0_droid", "pi0_libero"):
            f = ROOT / f"runs/policy_modes/mode_commitment/{m}/r4_{a.split}.npz"
            if not f.exists():
                continue
            z = np.load(f)
            sel = (z["k"] == 0) & (np.abs(z["eps"] - e) < 1e-6)
            am, c = np.abs(z["m"][sel]), z["chi"][sel]
            b = np.digitize(am, edges) - 1
            ym = [c[b == j].mean() if (b == j).sum() >= 5 else np.nan for j in range(len(mid))]
            A.plot(mid, ym, "o-", color=COL[m], lw=1.5, ms=5, label=f"{NAMES[m]} measured χ (n={sel.sum()} bases)")
        A.set_xlim(0, 3); A.set_ylim(-0.02, 0.62); A.grid(color="#eeeeee")
        A.set_xlabel("|m| = base's distance to the k=0 probe hyperplane (σ units)")
        A.set_title(f"F9  ε = {e}σ at k = 0", loc="left")
        if i == 0:
            A.set_ylabel("flip probability χ (mean per |m| bin)")
        A.legend(fontsize=7, frameon=False)
    save(fig, ROOT / "results/policy_modes/mode_commitment/figs", f"F9_chi_geometry_{a.split}")


if __name__ == "__main__":
    main()
