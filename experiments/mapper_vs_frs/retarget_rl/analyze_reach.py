"""retarget_rl step 0 analysis: reach of each steering knob (CPU). See DESIGN.md.

    analyze experiments.mapper_vs_frs.retarget_rl.analyze_reach --run runs/mapper_vs_frs/retarget_rl/full --out runs/mapper_vs_frs/retarget_rl/report
"""

import argparse
import json
from pathlib import Path

import numpy as np

ARMS = ("select16", "noise_push", "residual")
LABEL = {"pi0": "pi0 alone", "select16": "noise selection (16 typical)", "noise_push": "noise push (OOD allowed)",
         "residual": "residual"}
DIRS = {"+x": (1, 0), "-x": (-1, 0), "+y": (0, 1), "-y": (0, -1)}
HIT_CM = 2.0


def load(run):
    rows = []
    for f in sorted(Path(run).glob("*/episodes.jsonl")):
        rows += [json.loads(l) for l in open(f)]
    return rows


def med(x):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return (float(np.median(x)), len(x)) if x else (float("nan"), 0)


def fm(v, d=1):
    return "-" if v is None or not np.isfinite(v) else f"{v:.{d}f}"


def rate(x):
    x = list(x)
    return f"{np.mean(x):.2f} ({sum(x)}/{len(x)})" if x else "-"


def enrich(rows):
    ref = {(r["task"], r["seed"]): r for r in rows if r["arm"] == "pi0"}
    for r in rows:
        r["close_xy"] = np.array(r["close"]["xyz"][:2]) if r["close"] else None
        p0 = ref.get((r["task"], r["seed"]))
        r["p0"] = np.array(p0["close"]["xyz"][:2]) if p0 is not None and p0.get("close") else None
        r["err"] = float(np.linalg.norm(r["close_xy"] - np.array(r["g"]))) if r["close_xy"] is not None and r["g"] else None
        r["hit"] = r["err"] is not None and r["err"] <= HIT_CM
        r["shift"] = None
        if r["kind"] == "offset" and r["close_xy"] is not None and r["p0"] is not None:
            d, cm = r["target"][:2], float(r["target"][2:])
            r["dir"], r["cm"] = d, cm
            r["shift"] = float((r["close_xy"] - r["p0"]) @ np.array(DIRS[d]))
        elif r["kind"] == "offset":
            r["dir"], r["cm"] = r["target"][:2], float(r["target"][2:])
        us = [np.abs(c["u"]).mean() for c in r["chunks"] if "u" in c]
        r["u_mean"] = float(np.mean(us)) if us else 0.0
        steer = [c for c in r["chunks"] if "pred_err" in c]
        r["typ_steer"] = float(np.mean([c["typ"] for c in steer])) if steer else r["typ_mean"]
    return ref


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = load(a.run)
    ref = enrich(rows)
    tasks = sorted({r["task"] for r in rows})
    L, S = [], {}
    L.append("# retarget_rl step 0: how far can each knob move pi0's grasp point? (pi0-LIBERO, closed loop)\n")
    L.append("A controller steers only the hand's x/y toward a target g at every 8-step re-plan, until pi0 first "
             "closes the gripper; then pi0 runs alone. Close point = hand x/y at that first close. "
             f"Hit = close point within {HIT_CM:g} cm of g. Shift = close point minus pi0-alone's close point (same "
             "initial state), along the asked direction. Typicality |z|²/n over the 7 action dims while steering: "
             "1 ± 0.05 for N(0, I).\n")
    sanity = {}
    for f in sorted(Path(a.run).glob("*/sanity.json")):
        sanity[f.parent.name] = json.loads(f.read_text())
    L.append("Sanity: " + "; ".join(f"{k}: " + ", ".join(f"{kk} {v:.3g}" for kk, v in s.items())
                                     for k, s in sanity.items()) + "\n")
    S["sanity"] = sanity
    # pi0 reference
    L.append("## pi0 alone (reference)\n")
    L.append("| task | initial states | closes the gripper | lifts something | task success |")
    L.append("|---|---:|---|---|---|")
    for t in tasks:
        rr = [r for r in ref.values() if r["task"] == t]
        L.append(f"| {t} | {len(rr)} | {rate(r['close'] is not None for r in rr)} | "
                 f"{rate(r['lifted'] is not None for r in rr)} | {rate(r['success'] for r in rr)} |")
    L.append("")
    # reach table
    L.append("## Reach: offset targets (pooled over 4 directions and both tasks)\n")
    L.append("| knob | asked (cm) | median shift (cm, n) | median error to g (cm) | pi0 alone's error to g (cm) | hit | closes | lifts something | "
             "typicality | mean asked offset \\|u\\| (action units) |")
    L.append("|---|---:|---|---:|---:|---|---|---|---:|---:|")
    S["reach"] = {}
    cms = sorted({r["cm"] for r in rows if r["kind"] == "offset"})
    for arm in ARMS:
        for cm in cms:
            rr = [r for r in rows if r["arm"] == arm and r["kind"] == "offset" and r["cm"] == cm]
            if not rr:
                continue
            sh, n = med([r["shift"] for r in rr])
            er, _ = med([r["err"] for r in rr])
            ty, _ = med([r["typ_steer"] for r in rr])
            um, _ = med([r["u_mean"] for r in rr])
            hit = [r["hit"] for r in rr]
            e0, _ = med([float(np.linalg.norm(r["p0"] - np.array(r["g"]))) if r["p0"] is not None else None for r in rr])
            S["reach"][f"{arm}_{cm:g}"] = dict(shift=sh, n=n, err=er, err_pi0=e0, hit=float(np.mean(hit)), typ=ty, u=um)
            L.append(f"| {LABEL[arm]} | {cm:g} | {fm(sh)} ({n}) | {fm(er)} | {fm(e0)} | {rate(hit)} | "
                     f"{rate(r['close'] is not None for r in rr)} | {rate(r['lifted'] is not None for r in rr)} | "
                     f"{fm(ty, 2)} | {fm(um, 2)} |")
    L.append("")
    L.append("### Per direction, 8 cm (median shift cm / hit rate)\n")
    L.append("| task | knob | " + " | ".join(DIRS) + " |")
    L.append("|---|---|" + "---|" * len(DIRS))
    for t in tasks:
        for arm in ARMS:
            cells = []
            for d in DIRS:
                rr = [r for r in rows if r["arm"] == arm and r["task"] == t and r["kind"] == "offset"
                      and r["dir"] == d and r["cm"] == max(cms or [0])]
                sh, n = med([r["shift"] for r in rr])
                cells.append(f"{fm(sh)} / {np.mean([r['hit'] for r in rr]):.2f}" if rr else "-")
            L.append(f"| {t} | {LABEL[arm]} | " + " | ".join(cells) + " |")
    L.append("")
    # own
    L.append("## Pointing at pi0's own object\n")
    L.append("| task | knob | error to object (cm) | lifts the object | task success | pi0 alone success |")
    L.append("|---|---|---:|---|---|---|")
    S["own"] = {}
    for t in tasks:
        base = [r for r in ref.values() if r["task"] == t]
        for arm in ARMS:
            rr = [r for r in rows if r["arm"] == arm and r["task"] == t and r["kind"] == "own"]
            if not rr:
                continue
            er, _ = med([r["err"] for r in rr])
            S["own"][f"{t}_{arm}"] = dict(success=float(np.mean([r["success"] for r in rr])), n=len(rr))
            L.append(f"| {t} | {LABEL[arm]} | {fm(er)} | "
                     f"{rate((r['lifted'] or {}).get('body') == r['named'] for r in rr)} | "
                     f"{rate(r['success'] for r in rr)} | {rate(r['success'] for r in base)} |")
    L.append("")
    # other
    L.append("## Pointing at another object (\"grasp that one\")\n")
    L.append("| task | knob | targets | error to object (cm) | hit | lifts the named object | lifts the task's object instead |")
    L.append("|---|---|---:|---:|---|---|---|")
    S["other"] = {}
    for t in tasks:
        for arm in ARMS:
            rr = [r for r in rows if r["arm"] == arm and r["task"] == t and r["kind"] == "other"]
            if not rr:
                continue
            own = ref[(t, rr[0]["seed"])]
            er, _ = med([r["err"] for r in rr])
            named = [(r["lifted"] or {}).get("body") == r["named"] for r in rr]
            S["other"][f"{t}_{arm}"] = dict(lift_named=float(np.mean(named)), n=len(rr))
            interest = {rx["seed"]: rx["named"] for rx in rows if rx["task"] == t and rx["kind"] == "own"}
            L.append(f"| {t} | {LABEL[arm]} | {len(rr)} | {fm(er)} | {rate(r['hit'] for r in rr)} | {rate(named)} | "
                     f"{rate((r['lifted'] or {}).get('body') is not None and (r['lifted'] or {}).get('body') == interest.get(r['seed']) for r in rr)} |")
    L.append("")
    # decision
    r8 = {arm: S["reach"].get(f"{arm}_{max(cms or [0]):g}") for arm in ARMS}
    L.append("## Decision (DESIGN.md rule)\n")
    if all(r8.values()):
        hp, hr, hs = r8["noise_push"]["hit"], r8["residual"]["hit"], r8["select16"]["hit"]
        if hr > 0 and hp >= 0.8 * hr:
            v = (f"noise push hits 8 cm targets at {hp:.2f} vs residual {hr:.2f} (≥ 0.8×): f can output noise alone; "
                 "compare lift rates next.")
        elif hr > 0:
            v = (f"noise push hits 8 cm targets at {hp:.2f} vs residual {hr:.2f} (< 0.8×): f needs a residual for reach.")
        else:
            v = "neither knob hits 8 cm targets: the controller or the 2 cm hit radius is the limit; inspect shifts."
        if hs >= 0.8 * max(hr, hp, 1e-9) and hs > 0:
            v += f" Noise selection alone already hits {hs:.2f}: a typical-noise sampler may be enough."
        L.append(v + "\n")
        S["decision"] = v
    (out / "summary.md").write_text("\n".join(L) + "\n")
    (out / "summary.json").write_text(json.dumps(S, indent=1, default=float))
    try:
        figure(rows, ref, cms, out)
    except Exception as e:      # figure is optional
        print("figure failed:", e)
    print("\n".join(L))


def figure(rows, ref, cms, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"select16": "#1f77b4", "noise_push": "#d62728", "residual": "#2ca02c"}
    tasks = sorted({r["task"] for r in rows})
    fig, ax = plt.subplots(1, 1 + len(tasks), figsize=(5 * (1 + len(tasks)), 4.4))
    for arm in ARMS:
        y = [med([r["shift"] for r in rows if r["arm"] == arm and r["kind"] == "offset" and r["cm"] == cm])[0]
             for cm in cms]
        ax[0].plot(cms, y, "o-", color=col[arm], label=LABEL[arm])
    ax[0].plot([0, max(cms or [1])], [0, max(cms or [1])], "k--", lw=0.8, label="reaches g")
    ax[0].set(xlabel="asked offset (cm)", ylabel="median shift of the close point (cm)", title="(a) reach")
    ax[0].legend(fontsize=8)
    for i, t in enumerate(tasks):
        a = ax[1 + i]
        for r in rows:
            if r["task"] != t or r["kind"] != "offset" or r["close_xy"] is None or r["arm"] not in col:
                continue
            o = np.array(r["g"]) - np.array(DIRS[r["dir"]]) * r["cm"]   # object start
            d = r["close_xy"] - o
            gg = np.array(r["g"]) - o
            a.plot([gg[1]], [gg[0]], "x", color="k", ms=5)
            a.plot([d[1]], [d[0]], "o", color=col[r["arm"]], ms=4, alpha=0.6)
        a.axhline(0, color="0.8", lw=0.6)
        a.axvline(0, color="0.8", lw=0.6)
        a.set(xlabel="y − object (cm)", ylabel="x − object (cm)", title=f"(b) task {t}: close points (x = target)",
              aspect="equal")
    fig.tight_layout()
    fig.savefig(out / "fig_reach.png", dpi=110)


if __name__ == "__main__":
    main()
