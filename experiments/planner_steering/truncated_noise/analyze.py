"""truncated_noise analysis (CPU).

    python -m experiments.planner_steering.truncated_noise.analyze --closed runs/planner_steering/truncated_noise/closed --calib runs/planner_steering/truncated_noise/calib --out runs/planner_steering/truncated_noise/report
"""

import argparse
import json
from pathlib import Path

import numpy as np

ARMS = ("pi0", "trunc", "resid_matched", "resid_full", "best4")
NAME = dict(pi0="pi0 alone", trunc="truncated noise", resid_matched="matched residual", resid_full="full residual",
            best4="best of 4")
COLORS = dict(pi0="#9c9c9c", trunc="#f47230", resid_matched="#257de0", resid_full="#00b894", best4="#f2a600")


def load(closed):
    eps = []
    for f in sorted(Path(closed).glob("*/episodes.jsonl")):
        eps += [json.loads(l) for l in open(f)]
    return eps


def cell(eps):
    if not eps:
        return None
    fh = [e["first_hold"] for e in eps if e["first_hold"] is not None]
    he = [e["hold_err"] for e in eps if e["hold_err"] is not None]
    return dict(n=len(eps), success=int(sum(e["success"] for e in eps)), steps=float(np.mean([e["steps"] for e in eps])),
                steps_success=float(np.median([e["steps"] for e in eps if e["success"]])) if any(e["success"] for e in eps) else None,
                first_hold=float(np.median(fh)) if fh else None, held=len(fh), hold_err=float(np.median(he)) if he else None,
                calls=float(np.mean([e["calls"] for e in eps])),
                steered=float(np.mean([e["steered_steps"] / max(e["steps"], 1) for e in eps])),
                typ=float(np.median([e["typ_mean"] for e in eps if e["typ_mean"] is not None])),
                container_moved=float(np.median([e["container_moved_cm"] for e in eps])))


def analyze(eps):
    tasks = sorted({e["task"] for e in eps})
    errs = sorted({float(e["err_cm"]) for e in eps})
    S = dict(tasks=tasks, errors=errs, cells={})
    for task in tasks + ["all"]:
        for err in errs:
            for arm in ARMS:
                sel = [e for e in eps if (task == "all" or e["task"] == task) and float(e["err_cm"]) == err and e["arm"] == arm]
                S["cells"][f"{task}|{err:g}|{arm}"] = cell(sel)
    rule = {}
    for err in errs:
        g = lambda arm: (S["cells"].get(f"all|{err:g}|{arm}") or {}).get("success", 0)
        fh = lambda arm: (S["cells"].get(f"all|{err:g}|{arm}") or {}).get("first_hold")
        # first hold compared on pairs (same task, error, seed; both arms held): the unpaired medians mix different
        # episodes and tasks (task 58 holds late and rarely), which can fake an "earlier" result.
        by = {(e["task"], e["seed"], e["arm"]): e for e in eps if float(e["err_cm"]) == err}
        pairs = [(by[(t, s, "trunc")]["first_hold"], by[(t, s, "resid_matched")]["first_hold"])
                 for (t, s, a) in by if a == "trunc" and (t, s, "resid_matched") in by
                 and by[(t, s, "trunc")]["first_hold"] is not None and by[(t, s, "resid_matched")]["first_hold"] is not None]
        pa = np.array(pairs, float).reshape(-1, 2)
        rule[f"{err:g}"] = dict(trunc=g("trunc"), resid_matched=g("resid_matched"), resid_full=g("resid_full"),
                                pi0=g("pi0"), best4=g("best4"), first_hold_trunc=fh("trunc"),
                                first_hold_resid_matched=fh("resid_matched"), pairs=len(pa),
                                paired_trunc=float(np.median(pa[:, 0])) if len(pa) else None,
                                paired_matched=float(np.median(pa[:, 1])) if len(pa) else None,
                                trunc_earlier=int((pa[:, 0] < pa[:, 1]).sum()), trunc_later=int((pa[:, 0] > pa[:, 1]).sum()))
    ok = any(r["trunc"] >= r["resid_matched"] + 3 for r in rule.values())
    hi = max(errs)
    ok &= rule[f"{hi:g}"]["trunc"] >= rule[f"{hi:g}"]["resid_full"] - 3
    early = any(r["pairs"] >= 5 and r["paired_trunc"] <= 0.85 * r["paired_matched"] and r["trunc_earlier"] > 2 * r["trunc_later"]
                for r in rule.values())
    weak = all(abs(r["trunc"] - r["pi0"]) <= 2 for r in rule.values())
    S["rule"] = rule
    S["verdict"] = ("noise useful" if ok or early else "too weak (noise can only select)" if weak else "residual suffices")
    return S


def figures(out, S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                         "grid.linewidth": 0.6, "font.size": 9, "axes.edgecolor": "#9c9c9c"})
    groups = [(t, e) for t in S["tasks"] + ["all"] for e in S["errors"]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    w = 0.8 / len(ARMS)
    for k, arm in enumerate(ARMS):
        cs = [S["cells"].get(f"{t}|{e:g}|{arm}") for t, e in groups]
        axes[0].bar(np.arange(len(groups)) + (k - 2) * w, [c["success"] / c["n"] if c else np.nan for c in cs],
                    width=w * 0.9, color=COLORS[arm], label=NAME[arm])
        axes[1].bar(np.arange(len(groups)) + (k - 2) * w,
                    [c["first_hold"] if c and c["first_hold"] is not None else np.nan for c in cs], width=w * 0.9,
                    color=COLORS[arm], label=NAME[arm])
    labels = [f"task {t}\n{e:g} cm error" if t != "all" else f"both tasks\n{e:g} cm error" for t, e in groups]
    for ax, title, yl in ((axes[0], "Success rate", "success"), (axes[1], "Step of the first hold (median over episodes that held; unpaired)", "step")):
        ax.set_xticks(np.arange(len(groups)), labels, fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel(yl)
    axes[0].set_ylim(0, 1.03)
    axes[0].legend(fontsize=7, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "fig_closed.png", dpi=130)
    plt.close(fig)


def report(S, calib_md):
    f = lambda x, n=0: "—" if x is None else f"{x:.{n}f}"
    md = ["# truncated_noise: one planner call, then truncated noise toward the target (pi0-LIBERO, closed loop)", "",
          "## S1: offline calibration", "", calib_md.split("\n", 2)[2] if calib_md else "(missing)", "", "## S3: closed loop", ""]
    for task in S["tasks"] + ["all"]:
        md += [f"### {'task ' + str(task) if task != 'all' else 'both tasks'}", "",
               "| error | arm | success | mean steps | steps (successes, median) | first hold (median step; episodes held) | "
               "grasp error (cm) | planner calls | steered share | noise |z|²/n | container moved (cm) |",
               "|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|"]
        for err in S["errors"]:
            for arm in ARMS:
                c = S["cells"].get(f"{task}|{err:g}|{arm}")
                if not c:
                    continue
                md.append(f"| {err:g} | {NAME[arm]} | **{c['success']}/{c['n']}** | {f(c['steps'])} | {f(c['steps_success'])} | "
                          f"{f(c['first_hold'])} ({c['held']}) | {f(c['hold_err'], 1)} | {c['calls']:.1f} | {c['steered']:.2f} | "
                          f"{c['typ']:.3f} | {f(c['container_moved'], 1)} |")
        md.append("")
    md += ["## Decision rule", "", "| error | trunc | matched residual | full residual | best of 4 | pi0 | first hold, unpaired medians: trunc / matched | "
           "first hold, paired (n): trunc / matched; trunc earlier / later |",
           "|---:|---:|---:|---:|---:|---:|---|---|"]
    for err, r in S["rule"].items():
        md.append(f"| {err} | {r['trunc']} | {r['resid_matched']} | {r['resid_full']} | {r['best4']} | {r['pi0']} | "
                  f"{f(r['first_hold_trunc'])} / {f(r['first_hold_resid_matched'])} | ({r['pairs']}) {f(r['paired_trunc'])} / "
                  f"{f(r['paired_matched'])}; {r['trunc_earlier']} / {r['trunc_later']} |")
    md += ["", "Success counts are of 20 (10 seeds × 2 tasks). \"Earlier\" needs ≥ 5 pairs, a paired median ≤ 85 % of the "
           "residual's, and earlier in more than twice as many pairs as later.", "", f"Verdict: **{S['verdict']}**", "", "Figure: `fig_closed.png`."]
    return "\n".join(md)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--closed", required=True)
    p.add_argument("--calib", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise SystemExit(f"{out}/summary.json exists; use a new --out")
    S = analyze(load(a.closed))
    cal = Path(a.calib)
    S["calib"] = json.loads((cal / "calib.json").read_text()) if (cal / "calib.json").exists() else None
    figures(out, S)
    (out / "summary.json").write_text(json.dumps(S, indent=2) + "\n")
    calib_md = (cal / "summary.md").read_text() if (cal / "summary.md").exists() else ""
    (out / "summary.md").write_text(report(S, calib_md) + "\n")
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
