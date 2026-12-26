"""mode_commitment R5 (CPU, no new decoding): what are pi0.5-DROID's two motion modes? Plot both modes' hand trajectories
next to the camera images, and measure whether the modes differ in direction ("which way") or in extent ("how far").

    python -m experiments.policy_modes.mode_commitment.motion_modes --out runs/policy_modes/mode_commitment/r5_motion_modes

Data: runs/policy_modes/mode_commitment/pi05_droid/{dev,test}/s*.npz (512 samples per state, env actions rows 0-9, mode labels) and the
noise_diversity frames (images, joints, logged human motion). Robot base frame: x forward, y left, z up (Franka).
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from experiments.policy_modes.noise_diversity.analyze import NULL_P99, ratio_pc1
from rid.droid_data import fk

H = 8


def trajectories(env, q0, calib):
    """env (n, >=8, 8) joint velocity actions -> hand positions (n, H+1, 3) cm relative to the start."""
    v = np.clip(env[:, :H, :7].astype(np.float64), -1, 1)
    q = q0[None, None] + np.cumsum(v * np.asarray(calib["jv_scale"]), axis=1)
    q = np.concatenate([np.repeat(q0[None, None], len(v), 0), q], 1)
    p = fk(q, calib["fk_tool"]) * 100
    return p - p[:, :1]


def main(argv=None):
    pa = argparse.ArgumentParser()
    pa.add_argument("--root", default="runs/policy_modes/mode_commitment/pi05_droid")
    pa.add_argument("--out", required=True)
    pa.add_argument("--per-page", type=int, default=6)
    a = pa.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    F = np.load("runs/policy_modes/noise_diversity/finetuned/frames.npz")
    calib = json.load(open("runs/policy_modes/noise_diversity/finetuned/calib.json"))
    rng = np.random.default_rng(0)
    rows = []
    for sp in ("dev", "test"):
        for fj in sorted(glob.glob(f"{a.root}/{sp}/s*.json")):
            m = json.load(open(fj))
            if not (m["choice"] and m["kind"] == "motion"):
                continue
            d = np.load(fj.replace(".json", ".npz"))
            s = m["state"]
            P = trajectories(d["env"], F["joint"][s].astype(np.float64), calib)
            lab = d["lab"].astype(int)
            D = P[:, -1]
            mA, mB = D[lab == 0].mean(0), D[lab == 1].mean(0)
            mean = D.mean(0)
            u = mean / (np.linalg.norm(mean) + 1e-9)
            delta = mB - mA
            par = float(delta @ u)
            perp = delta - par * u
            human = (F["logged_cart"][s] - F["logged_cart"][s][0]) * 100
            hD = human[-1]
            near = "A" if np.linalg.norm(hD - mA) < np.linalg.norm(hD - mB) else "B"
            cosAB = float(mA @ mB / (np.linalg.norm(mA) * np.linalg.norm(mB) + 1e-9))
            r1 = ratio_pc1(D[rng.choice(len(D), 32, replace=False)])
            r1_all = ratio_pc1(D)
            rows.append(dict(split=sp, state=s, episode=m["episode"], prompt=str(F["prompt"][s]), t=int(F["t"][s]),
                             p_B=m["p_B"], gap=float(np.linalg.norm(delta)), motion=float(np.linalg.norm(mean)),
                             par=par, perp=float(np.linalg.norm(perp)), perp_xyz=perp.tolist(), delta=delta.tolist(),
                             mA=mA.tolist(), mB=mB.tolist(), cosAB=cosAB, angle=float(np.degrees(np.arccos(np.clip(cosAB, -1, 1)))),
                             bimodal_ratio=r1_all, bimodal_beyond_gauss=bool(r1_all > NULL_P99),
                             human=hD.tolist(), human_near=near,
                             _P=P, _lab=lab, _human=human))
    rows.sort(key=lambda r: -r["bimodal_ratio"])

    # summary
    n = len(rows)
    md = ["# mode_commitment R5: pi0.5-DROID's motion modes, looked at", "",
          f"{n} states with a real motion choice (primitives definition: 2-means on the 8-step hand displacement, minority "
          ">= 20 %, centres >= 2 cm apart), dev + test, 512 samples each. Robot base frame: x forward, y left, z up.", "",
          "- 'along' = component of the mode difference (B - A) along the mean motion: the modes differ in how far / fast "
          "the hand goes. 'across' = the rest: the modes go different ways.",
          f"- 'bimodal' = 2-means gap along PC1 / pooled within sd, all 512 samples (a single Gaussian with K = 32 gives "
          f"p99 {NULL_P99:.2f}; with 512 samples the null is lower, so this is conservative for 'unimodal').", "",
          "| state | split | prompt | p_B | gap cm | motion cm | along cm | across cm | across: x / y / z | angle A-B deg | bimodal ratio | human nearer |",
          "|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|"]
    for r in rows:
        px = r["perp_xyz"]
        md.append(f"| s{r['state']} | {r['split']} | {r['prompt'][:48]} | {r['p_B']:.2f} | {r['gap']:.1f} | {r['motion']:.1f} | "
                  f"{r['par']:+.1f} | {r['perp']:.1f} | {px[0]:+.1f} / {px[1]:+.1f} / {px[2]:+.1f} | {r['angle']:.0f} | "
                  f"{r['bimodal_ratio']:.2f} | {r['human_near']} |")
    par = np.abs([r["par"] for r in rows])
    perp = np.array([r["perp"] for r in rows])
    lat = np.array([abs(r["perp_xyz"][1]) / (np.linalg.norm(r["perp_xyz"]) + 1e-9) for r in rows])
    S = dict(n=n, median_gap=float(np.median([r["gap"] for r in rows])),
             share_across_dominant=float(np.mean(perp > par)), median_along=float(np.median(par)),
             median_across=float(np.median(perp)), median_angle=float(np.median([r["angle"] for r in rows])),
             share_angle_gt30=float(np.mean([r["angle"] > 30 for r in rows])),
             share_bimodal_beyond_gauss=float(np.mean([r["bimodal_beyond_gauss"] for r in rows])),
             share_across_mostly_lateral=float(np.mean(lat[perp > par] > 0.7)) if (perp > par).any() else None,
             episodes=len({r["episode"] for r in rows}))
    nA = np.array([np.linalg.norm(r["mA"]) for r in rows])
    nB = np.array([np.linalg.norm(r["mB"]) for r in rows])
    short = np.minimum(nA, nB) / np.maximum(nA, nB)
    S.update(short_long_median=float(np.median(short)), share_short_below_half=float(np.mean(short < 0.5)),
             human_nearer_longer=float(np.mean([(a > b) == (r["human_near"] == "A") for a, b, r in zip(nA, nB, rows)])),
             majority_is_longer=float(np.mean([(a >= b) for a, b in zip(nA, nB)])),
             similar_size_and_angle_gt30=[r["state"] for r, s in zip(rows, short) if s >= 0.7 and r["angle"] > 30])
    md += ["", "## Summary", "",
           f"- {n} states from {S['episodes']} episodes; median gap between the mode means {S['median_gap']:.1f} cm",
           f"- the modes differ mostly ACROSS the motion (different way) in {S['share_across_dominant']:.0%} of states; "
           f"median along {S['median_along']:.1f} cm vs across {S['median_across']:.1f} cm",
           f"- angle between the two modes' mean motions: median {S['median_angle']:.0f} deg; > 30 deg in {S['share_angle_gt30']:.0%}",
           f"- of the across-dominant states, the difference is mostly lateral (|y| > 0.7 of it): "
           f"{S['share_across_mostly_lateral'] if S['share_across_mostly_lateral'] is None else format(S['share_across_mostly_lateral'], '.0%')}",
           f"- clearly bimodal along PC1 (beyond the K = 32 Gaussian p99): {S['share_bimodal_beyond_gauss']:.0%}; the rest "
           "look like one elongated cloud cut in two",
           f"- the shorter mode's mean motion / the longer one's: median {S['short_long_median']:.2f}; below 0.5 in "
           f"{S['share_short_below_half']:.0%} of states (one mode goes, the other hesitates); the majority mode is the "
           f"longer one in {S['majority_is_longer']:.0%}",
           f"- two modes of similar size (ratio >= 0.7) going > 30 deg apart: states {S['similar_size_and_angle_gt30']}",
           f"- the logged human motion is nearer the longer mode in {S['human_nearer_longer']:.0%} of states (the "
           "teleoperators themselves paused about half the time)"]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    json.dump(dict(summary=S, states=[{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]),
              open(out / "summary.json", "w"), indent=1)
    pages(out, rows, F, a.per_page)
    print("\n".join(md))


def pages(out, rows, F, per):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    CA, CB = "#257de0", "#f47230"
    for pg in range(0, len(rows), per):
        chunk = rows[pg:pg + per]
        fig, ax = plt.subplots(len(chunk), 4, figsize=(15, 3.4 * len(chunk)),
                               gridspec_kw=dict(width_ratios=[1, 1, 1.15, 1.15]))
        ax = np.atleast_2d(ax)
        for i, r in enumerate(chunk):
            s = r["state"]
            ax[i, 0].imshow(F["front"][s]); ax[i, 0].axis("off")
            ax[i, 0].set_title(f"s{s} ({r['split']}) t={r['t']}: {r['prompt'][:40]}", fontsize=8, loc="left")
            ax[i, 1].imshow(F["wrist"][s]); ax[i, 1].axis("off"); ax[i, 1].set_title("wrist camera", fontsize=8, loc="left")
            P, lab, hum = r["_P"], r["_lab"], r["_human"]
            for j, (a0, a1, xl, yl) in enumerate(((1, 0, "y (left +) cm", "x (forward +) cm"), (1, 2, "y (left +) cm", "z (up +) cm"))):
                A = ax[i, 2 + j]
                for c, col in ((0, CA), (1, CB)):
                    idx = np.flatnonzero(lab == c)[:40]
                    for k in idx:
                        A.plot(P[k, :, a0], P[k, :, a1], color=col, lw=0.5, alpha=0.35)
                    mtr = P[lab == c].mean(0)
                    A.plot(mtr[:, a0], mtr[:, a1], color=col, lw=2.5,
                           label=f"mode {'AB'[c]} ({(lab == c).mean():.0%})")
                A.plot(hum[:, a0], hum[:, a1], "k--", lw=1.5, label="human (logged)")
                A.plot(0, 0, "ko", ms=4)
                A.set_xlabel(xl, fontsize=8); A.set_ylabel(yl, fontsize=8)
                A.invert_xaxis()          # +y (robot's left) drawn to the left
                A.set_aspect("equal", adjustable="datalim")
                A.tick_params(labelsize=7)
                for sp in ("top", "right"):
                    A.spines[sp].set_visible(False)
                if j == 0:
                    A.set_title(f"top view; gap {r['gap']:.1f} cm, along {r['par']:+.1f} / across {r['perp']:.1f}, "
                                f"bimodal {r['bimodal_ratio']:.1f}", fontsize=8, loc="left")
                    A.legend(fontsize=6.5, frameon=False)
                else:
                    A.set_title(f"side view; angle between modes {r['angle']:.0f} deg", fontsize=8, loc="left")
        fig.tight_layout()
        fig.savefig(out / f"modes_p{pg // per + 1}.png", dpi=110)
        plt.close(fig)


if __name__ == "__main__":
    main()
