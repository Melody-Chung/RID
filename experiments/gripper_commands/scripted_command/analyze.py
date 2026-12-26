"""scripted_command analysis (CPU): success of a gripper-only command by scenario, start height and arm.

    python -m experiments.gripper_commands.scripted_command.analyze --run runs/gripper_commands/scripted_command/full --out runs/gripper_commands/scripted_command/report
"""

import argparse
import json
from pathlib import Path

import numpy as np

ARMS = ("pi0", "noise_grip", "resid_grip", "noise_rand", "resid_script", "best8")
NAME = dict(pi0="pi0 alone", noise_grip="noise, gripper template", resid_grip="residual, gripper command",
            noise_rand="noise, random push", resid_script="residual + scripted height (upper bound)", best8="best of 8")
COLORS = dict(pi0="#9c9c9c", noise_grip="#f47230", resid_grip="#257de0", noise_rand="#f2a600", resid_script="#00b894",
              best8="#7a5af8")
TITLE = dict(A="A: grasp now (start height above the object)", B="B: release now (height above the container)",
             C="C: do not grasp (height above a distractor)")


def load(run):
    rows = []
    for f in sorted(Path(run).glob("*/rows.jsonl")):
        rows += [json.loads(l) for l in open(f)]
    return rows


def analyze(rows):
    ok = [r for r in rows if "setup_failed" not in r]
    S = dict(n_rows=len(rows), setup_failed={s: len({(r["task"], r["seed"], r["k"]) for r in rows
                                                       if r["scen"] == s and "setup_failed" in r}) for s in "ABC"},
             cells={}, rule={})
    for scen in "ABC":
        hs = sorted({r["h"] for r in ok if r["scen"] == scen})
        for h in hs + ["all"]:
            for arm in ARMS:
                sel = [r for r in ok if r["scen"] == scen and r["arm"] == arm and (h == "all" or r["h"] == h)]
                if not sel:
                    continue
                ct = [r["change_t"] for r in sel if r["change_t"] is not None]
                S["cells"][f"{scen}|{h}|{arm}"] = dict(
                    n=len(sel), success=int(sum(r["success"] for r in sel)), rate=float(np.mean([r["success"] for r in sel])),
                    change_t=float(np.median(ct)) if ct else None, obj_disp=float(np.median([r["obj_disp"] for r in sel])),
                    lifted=float(np.median([r["lifted_max"] for r in sel])), typ=float(np.median([r["typ"] for r in sel])),
                    by_task={str(t): float(np.mean([r["success"] for r in sel if r["task"] == t]))
                             for t in sorted({r["task"] for r in sel})})
        if scen in "AB" and len(hs) >= 2:
            hi = [r for r in ok if r["scen"] == scen and r["h"] in hs[-2:]]
            rate = lambda arm: float(np.mean([r["success"] for r in hi if r["arm"] == arm])) if any(r["arm"] == arm for r in hi) else float("nan")
            S["rule"][scen] = {a: rate(a) for a in ARMS}
    verdicts = []
    for scen, r in S["rule"].items():
        if r["noise_grip"] - r["resid_grip"] >= 0.2 and r["noise_grip"] - r["noise_rand"] >= 0.2:
            verdicts.append(f"{scen}: noise gives pi0's skill")
        elif all(abs(r["noise_grip"] - r[a]) < 0.1 for a in ("resid_grip",)):
            verdicts.append(f"{scen}: no closed-loop benefit")
        else:
            verdicts.append(f"{scen}: mixed")
    S["verdict"] = "; ".join(verdicts)
    return S


def figures(out, S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                         "grid.linewidth": 0.6, "font.size": 9, "axes.edgecolor": "#9c9c9c"})
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.9), sharey=True)
    for ax, scen in zip(axes, "ABC"):
        hs = sorted({float(k.split("|")[1]) for k in S["cells"] if k.startswith(scen + "|") and k.split("|")[1] != "all"})
        for arm in ARMS:
            ys = [S["cells"].get(f"{scen}|{h}|{arm}", {}).get("rate", np.nan) for h in hs]
            ax.plot(hs, ys, "-o", ms=4, lw=2, color=COLORS[arm], label=NAME[arm])
        ax.set_xticks(hs, [f"{h:g} cm" for h in hs])
        ax.set_title(TITLE[scen], fontsize=9)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("start height")
    axes[0].set_ylabel("success")
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig_success.png", dpi=130)
    plt.close(fig)


def report(S):
    f = lambda x, n=2: "—" if x is None else f"{x:.{n}f}"
    md = ["# scripted_command: gripper-only command through the noise vs as a residual (pi0-LIBERO, closed loop)", "",
          f"Rows: {S['n_rows']}; start states whose scripted setup failed (task, seed, condition): {S['setup_failed']}.", ""]
    for scen in "ABC":
        md += [f"## {TITLE[scen]}", "", "| start height | arm | success | rate | per task | gripper change (step) | "
               "object displacement (cm) | max lift (cm) | noise |z|²/n |", "|---|---|---:|---:|---|---:|---:|---:|---:|"]
        keys = [k for k in S["cells"] if k.startswith(scen + "|")]
        hs = sorted({k.split("|")[1] for k in keys}, key=lambda x: (x == "all", float(x) if x != "all" else 0))
        for h in hs:
            for arm in ARMS:
                c = S["cells"].get(f"{scen}|{h}|{arm}")
                if not c:
                    continue
                bt = ", ".join(f"{t}: {v:.2f}" for t, v in c["by_task"].items())
                md.append(f"| {h if h == 'all' else f'{float(h):g} cm'} | {NAME[arm]} | {c['success']}/{c['n']} | **{c['rate']:.2f}** | "
                          f"{bt} | {f(c['change_t'], 0)} | {f(c['obj_disp'], 1)} | {f(c['lifted'], 1)} | {c['typ']:.2f} |")
        md.append("")
    md += ["## Decision rule (two higher start heights, pooled)", "", "| scenario | " + " | ".join(NAME[a] for a in ARMS) + " |",
           "|---|" + "---:|" * len(ARMS)]
    for scen, r in S["rule"].items():
        md.append(f"| {scen} | " + " | ".join(f"{r[a]:.2f}" for a in ARMS) + " |")
    md += ["", f"Verdict: **{S['verdict']}**", "", "Figure: `fig_success.png`."]
    return "\n".join(md)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise SystemExit(f"{out}/summary.json exists; use a new --out")
    S = analyze(load(a.run))
    figures(out, S)
    (out / "summary.json").write_text(json.dumps(S, indent=2) + "\n")
    (out / "summary.md").write_text(report(S) + "\n")
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
