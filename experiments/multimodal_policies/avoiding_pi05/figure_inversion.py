"""avoiding_pi05 (inversion) (CPU): figure and bootstrap intervals. python -m experiments.multimodal_policies.avoiding_pi05.figure_inversion runs/multimodal_policies/avoiding_pi05/inversion/full runs/multimodal_policies/avoiding_pi05/inversion/report
Intervals: 2,000 resamples of the demonstrations (M1, M2) and of the target states and source demos (M3). Small policies: one figure row for seed 0, intervals per seed."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.multimodal_policies.avoiding_pi05.analyze_inversion import MAX_ERR, POL, auc, loo_acc

LEFT, RIGHT, INK, MUTE = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"
run, out = Path(sys.argv[1]), Path(sys.argv[2])


def load(nm):
    d = {k: v for k, v in np.load(run / f"{nm}.npz").items()}
    d["y"] = d["right"].astype(bool)
    d["ok"] = d["err_demo"] < MAX_ERR
    d["Z"] = d["z_demo"].reshape(len(d["row"]), -1).astype(float)
    d["mv"] = lambda x: ((x[..., 0] - d["zero"][0]) * d["cm_per_unit"][0]).sum(-1)
    return d


def m2(Z, y, row, idx):
    Z, y, row = Z[idx], y[idx], row[idx]
    W = [Z[(row == k) & y].mean(0) - Z[(row == k) & ~y].mean(0) for k in range(3)]
    P = [Z[row == k] @ np.mean([W[j] for j in range(3) if j != k], 0) for k in range(3)]
    return [auc(P[k], y[row == k]) for k in range(3)], P


def intervals(d, rng, B=2000):
    row, y, ok, Z, demo = d["row"], d["y"], d["ok"], d["Z"], d["demo"]
    by = {q: np.flatnonzero((demo == q) & ok) for q in np.unique(demo)}
    ql, qr = [[q for q in by if d["side0"][q] == s] for s in (0, 1)]
    med = np.median(d["mv"](d["x_samp"]), 1)
    G, sr = d["mv"](d["x_swap"]) > med[:, None], d["swap_right"].astype(bool)
    dg = G[:, sr].mean(1) - G[:, ~sr].mean(1)
    r = dict(m3=float(np.mean([dg[row == k].mean() for k in (1, 2)])))
    b2, b3, b1 = [], [], []
    for _ in range(B):
        pick = np.r_[rng.choice(ql, len(ql)), rng.choice(qr, len(qr))]
        idx = np.concatenate([by[q] for q in pick])
        b2.append(np.mean(m2(Z, y, row, idx)[0]))
        si, ri, li = [rng.choice(np.flatnonzero(row == k), (row == k).sum()) for k in (1, 2)], rng.choice(np.flatnonzero(sr), sr.sum()), rng.choice(np.flatnonzero(~sr), (~sr).sum())
        b3.append(np.mean([G[s][:, ri].mean() - G[s][:, li].mean() for s in si]))
    a = np.flatnonzero((row == 0) & ok)
    n1, n0, s1, s0 = y[a].sum(), (~y[a]).sum(), Z[a][y[a]].sum(0), Z[a][~y[a]].sum(0)
    c = [((Z[i] - (s0 - Z[i] * (not y[i])) / (n0 - (not y[i]))) ** 2).sum() > ((Z[i] - (s1 - Z[i] * y[i]) / (n1 - y[i])) ** 2).sum() for i in a]
    hit = np.array(c) == y[a]
    assert abs(hit.mean() - loo_acc(Z[a], y[a])) < 1e-9
    r["m1"], r["m2"] = float(hit.mean()), float(np.mean(m2(Z, y, row, np.flatnonzero(ok))[0]))
    b1 = rng.choice(hit, (B, len(hit))).mean(1)
    r.update({f"{k}_ci": np.percentile(b, [2.5, 97.5]).round(3).tolist() for k, b in (("m1", b1), ("m2", b2), ("m3", b3))})
    return r


def main():
    CI = {}
    for pol, names in POL.items():
        for nm in names:
            d = load(nm)
            d["side0"] = {q: int(d["y"][(d["demo"] == q) & (d["row"] == 0)][0]) for q in np.unique(d["demo"])}
            CI[nm] = intervals(d, np.random.default_rng(0))
            print(nm, CI[nm], flush=True)
    json.dump(CI, open(out / "intervals.json", "w"), indent=1)
    R = json.load(open(out / "inversion.json"))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE, "text.color": INK})
    fig, ax = plt.subplots(2, 3, figsize=(11, 7.4), sharex="row", sharey="row")
    modes = json.load(open(run.parent / "check_modes.json"))
    for i, (pol, nm, t) in enumerate((("pi05", "pi05", "π0.5 (VLA)"), ("k2", "flow_s0_k2", "small policy, 2,000 steps"))):
        d = load(nm)
        A, P = m2(d["Z"], d["y"], d["row"], np.flatnonzero(d["ok"]))
        mv = d["mv"](d["x_demo"])[d["ok"]]
        yy, rr = d["y"][d["ok"]], d["row"][d["ok"]]
        for k in range(3):
            a, p = ax[i, k], P[k] / np.std(np.concatenate(P))
            for s, c, l in ((0, LEFT, "demo goes left"), (1, RIGHT, "demo goes right")):
                q = yy[rr == k] == s
                a.scatter(p[q], mv[rr == k][q], s=30, color=c, edgecolor="white", linewidth=.7, label=l, alpha=.9)
            a.axhline(0, color="#e1e0d9", lw=1, zorder=0)
            a.text(0, 1.11, ("row 1 (start, one image)", "row 2", "row 3")[k] + f": AUC {A[k]:.2f}", transform=a.transAxes, fontsize=11.5, color=INK)
            a.text(0, 1.03, f"alone, the policy goes the demo's way {modes[pol]['way'][k]:.0%}", transform=a.transAxes, fontsize=9.5, color=MUTE)
            a.spines[["top", "right"]].set_visible(False)
            if i == 1:
                a.set_xlabel("recovered noise along the direction\nfound at the other two rows (SD)")
        ax[i, 0].set_ylabel(f"{t}\ndemo's sideways motion (cm)")
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=2, frameon=False, bbox_to_anchor=(.995, .965))
    fig.suptitle("The noise recovered from a demonstration tells left from right with a direction learned at other states (π0.5)", x=.01, ha="left", fontsize=12.5, y=.985)
    fig.tight_layout(rect=(0, 0, 1, .94), h_pad=2)
    fig.savefig(out / "fig1_recovered_noise.png", dpi=170)


if __name__ == "__main__":
    main()
