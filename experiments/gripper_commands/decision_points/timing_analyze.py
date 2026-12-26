"""decision_points timing follow-up, analysis (CPU): does a gripper noise push shift the switch time, and does the whole grasp
sequence (arm slow-down, height at the switch) move with it?

    python -m experiments.gripper_commands.decision_points.timing_analyze --raw runs/gripper_commands/decision_points/timing/raw.npz --out runs/gripper_commands/decision_points/timing/report
"""

import argparse
import json
from pathlib import Path

import numpy as np


def tau(G, closed):
    """G (..., H) gripper commands -> first step in the other state (np.inf if none)."""
    other = (G <= 0) if closed else (G > 0)
    return np.where(other.any(-1), other.argmax(-1), np.inf).astype(float)


def fm(v, fmt):
    return "-" if v is None or (isinstance(v, float) and not np.isfinite(v)) else fmt.format(v)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = np.load(a.raw)
    G, P, cur, alphas = d["G"], d["P"], d["cur_closed"], d["alphas"]
    S, C, K, H = G.shape
    na = len(alphas)
    conds = [("natural", 0.0)] + [("earlier", float(x)) for x in alphas] + [("later", float(x)) for x in alphas]
    T = np.stack([tau(G[s], cur[s]) for s in range(S)])            # (S, C, K)
    # per state x condition
    rows = []
    for c, (name, al) in enumerate(conds):
        t, t0 = T[:, c], T[:, 0]
        fin0, fin = np.isfinite(t0), np.isfinite(t)
        both = fin0 & fin
        shift = np.where(both, t - t0, np.nan)
        # switches created / cancelled within the chunk, relative to the natural decode of the same noise
        created = (~fin0 & fin).sum() / max((~fin0).sum(), 1)
        cancelled = (fin0 & ~fin).sum() / max(fin0.sum(), 1)
        in8 = (t < 8).mean()
        # hand height (z) and speed at the switch, for samples that switch
        zs, sp = [], []
        for s in range(S):
            for k in range(K):
                if np.isfinite(t[s, k]):
                    ti = int(t[s, k])
                    zs.append(P[s, c, k, ti, 2])
                    lo, hi = max(ti - 2, 0), min(ti + 1, H)
                    sp.append(np.linalg.norm(np.diff(P[s, c, k, lo:hi + 1], axis=0), axis=1).mean() if hi > lo else np.nan)
        rows.append(dict(cond=name, alpha=al, tau_median=float(np.nanmedian(np.where(fin, t, np.nan))),
                         switch_in_8=float(in8), switch_in_chunk=float(fin.mean()),
                         shift_median=float(np.nanmedian(shift)), shift_iqr=[float(x) for x in np.nanpercentile(shift, [25, 75])],
                         share_earlier=float(np.nanmean(shift < 0)), share_later=float(np.nanmean(shift > 0)),
                         created=float(created), cancelled=float(cancelled),
                         z_at_switch_median=float(np.median(zs)) if zs else None,
                         speed_at_switch_median=float(np.nanmedian(sp)) if sp else None))
    # does the hand path move with the switch? compare pushed path aligned at its own switch vs natural path aligned
    def aligned_gap(c):
        gaps, gaps_un = [], []
        for s in range(S):
            for k in range(K):
                t0, t1 = T[s, 0, k], T[s, c, k]
                if not (np.isfinite(t0) and np.isfinite(t1)) or t0 == t1:
                    continue
                t0, t1 = int(t0), int(t1)
                w = range(-3, 6)
                A0 = np.array([P[s, 0, k, t0 + j] - P[s, 0, k, t0] for j in w if 0 <= t0 + j <= H and 0 <= t1 + j <= H])
                A1 = np.array([P[s, c, k, t1 + j] - P[s, c, k, t1] for j in w if 0 <= t0 + j <= H and 0 <= t1 + j <= H])
                U1 = np.array([P[s, c, k, t0 + j] - P[s, c, k, t0] for j in w if 0 <= t0 + j <= H and 0 <= t1 + j <= H])
                if len(A0) < 4:
                    continue
                gaps.append(np.linalg.norm(A1 - A0, axis=1).mean())
                gaps_un.append(np.linalg.norm(U1 - A0, axis=1).mean())
        return (float(np.median(gaps)) if gaps else None, float(np.median(gaps_un)) if gaps_un else None, len(gaps))
    for c, r in enumerate(rows):
        if c == 0:
            continue
        r["path_gap_aligned_cm"], r["path_gap_same_step_cm"], r["path_pairs"] = aligned_gap(c)

    md = ["# decision_points follow-up: does a gripper noise push move the switch in time?", "",
          f"pi0-LIBERO, {S} gripper decision points (decision_points / jacobian states), all {K} saved noises per state, full {H}-step "
          "chunks. Push: noise dim 6 += alpha x grip template on every row (decision_points / scripted_command; scripted_command used 0.35). 'earlier' "
          "= toward the switch (close if open, open if closed), 'later' = away from it. tau = first step with the other "
          "gripper state. Shift = tau(pushed) - tau(natural) for the same noise. Height = hand z at the switch relative to "
          "the chunk start (cm, vlm_planner mapper).", "",
          "| push | alpha | switch within 8 steps | switch within the chunk | tau median | shift median (IQR) | earlier / later "
          "| switches created / cancelled | hand z at switch cm | hand speed at switch cm/step | path gap aligned at switch / same step cm |",
          "|---|---:|---:|---:|---:|---|---|---|---:|---:|---|"]
    for r in rows:
        pg = (f"{r['path_gap_aligned_cm']:.2f} / {r['path_gap_same_step_cm']:.2f} (n={r['path_pairs']})"
              if r.get("path_gap_aligned_cm") is not None else "-")
        md.append(f"| {r['cond']} | {r['alpha']:g} | {r['switch_in_8']:.0%} | {r['switch_in_chunk']:.0%} | {fm(r['tau_median'], '{:.0f}')} | "
                  f"{fm(r['shift_median'], '{:+.0f}')} ({fm(r['shift_iqr'][0], '{:+.0f}')}, {fm(r['shift_iqr'][1], '{:+.0f}')}) | "
                  f"{fm(r['share_earlier'], '{:.0%}')} / {fm(r['share_later'], '{:.0%}')} | {r['created']:.0%} / {r['cancelled']:.0%} | "
                  f"{fm(r['z_at_switch_median'], '{:+.2f}')} | {fm(r['speed_at_switch_median'], '{:.2f}')} | {pg} |")
    md += ["", "Reading: if the push only moves the timing, the shift is a few steps, few switches are created or cancelled, "
           "and the hand path aligned at the new switch matches the natural path aligned at the natural switch (small "
           "'aligned' gap, larger 'same step' gap). If the push makes the gripper switch at a different point of the motion "
           "(e.g. closes in the air), the height and speed at the switch change and the aligned gap stays large."]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    json.dump(dict(rows=rows, S=S, K=K), open(out / "summary.json", "w"), indent=1)
    figure(out / "fig_timing.png", T, conds, P, cur)
    print("\n".join(md))


def figure(path, T, conds, P, cur):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S, C, K = T.shape
    H = P.shape[3] - 1
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    cm_e, cm_l = plt.get_cmap("Blues"), plt.get_cmap("Oranges")
    n = (C - 1) // 2
    bins = np.arange(0, H + 3) - 0.5
    for c, (name, al) in enumerate(conds):
        t = np.where(np.isfinite(T[:, c]), T[:, c], H + 1).ravel()
        h, _ = np.histogram(t, bins)
        col = "k" if c == 0 else (cm_e(0.35 + 0.6 * (c - 1) / max(n - 1, 1)) if name == "earlier"
                                  else cm_l(0.35 + 0.6 * (c - 1 - n) / max(n - 1, 1)))
        ax[0].step(np.arange(0, H + 2), h / h.sum(), where="mid", color=col, lw=2 if c == 0 else 1.2,
                   label=f"{name} {al:g}" if c else "natural")
    ax[0].set_xlim(-0.5, 20.5)
    ax[0].set_xlabel("switch step (21+ = later / never)")
    ax[0].set_ylabel("share of samples")
    ax[0].legend(fontsize=7, frameon=False)
    ax[0].set_title("(a) when the gripper switches", loc="left", fontsize=9)
    for c, (name, al) in enumerate(conds):
        if c and al not in (0.35, 1.0):
            continue
        zs = []
        for s in range(S):
            for k in range(K):
                if np.isfinite(T[s, c, k]):
                    zs.append(P[s, c, k, int(T[s, c, k]), 2])
        col = "k" if c == 0 else ("#257de0" if name == "earlier" else "#f47230")
        ax[1].hist(zs, bins=30, histtype="step", density=True, color=col, lw=2 if c == 0 else 1.2,
                   ls="-" if al != 1.0 else "--", label=f"{name} {al:g}" if c else "natural")
    ax[1].set_xlabel("hand z at the switch, relative to the chunk start (cm)")
    ax[1].legend(fontsize=7, frameon=False)
    ax[1].set_title("(b) where the gripper switches (height)", loc="left", fontsize=9)
    for x in ax:
        for sp in ("top", "right"):
            x.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    main()
