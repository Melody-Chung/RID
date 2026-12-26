"""Summarize moka_rollout.py runs: which pot each model lifts first, vs the 50 human demos (moka_order.py).

    python -m experiments.policy_modes.subtask_order.moka_rollout_analyze --runs runs/policy_modes/subtask_order/moka_rollout/pi0 \
        runs/policy_modes/subtask_order/moka_rollout/pi05 --demos runs/policy_modes/subtask_order/moka_order/summary.json --out runs/policy_modes/subtask_order/moka_rollout/report
"""

import argparse
import json
from pathlib import Path

import numpy as np

NAME = {"moka_pot_2": "stove-side pot (moka_pot_2, demos' first)", "moka_pot_1": "far pot (moka_pot_1)"}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--demos", default="runs/policy_modes/subtask_order/moka_order/summary.json")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    demo = json.load(open(a.demos))
    md = ["# LIBERO-10 task 8 (put both moka pots on the stove): which pot do pi0 / pi0.5 pick first?", "",
          "Closed-loop rollouts, standard OpenPI evaluation (5 actions per re-plan, max 520 steps, init state = episode "
          "index). 'first' = first pot lifted > 3 cm (pot positions read after every re-plan). Human demos: "
          f"stove-side pot first in {demo['left_first']} / {demo['n']}.", "",
          "| model | episodes | success | stove-side pot first | far pot first | both in one re-plan | no pot lifted | "
          "second pot lifted | lift times median (first / second pot) |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    res = {}
    for run in a.runs:
        d = json.load(open(Path(run) / "episodes.json"))
        E = d["episodes"]
        name = Path(run).name
        n = len(E)
        c = {k: sum(e["first"] == k for e in E) for k in ("moka_pot_2", "moka_pot_1", "both", None)}
        second = sum(all(x is not None for x in e["t_lift"]) for e in E)
        t2 = [e["t_lift"][1] for e in E if e["t_lift"][1] is not None]
        t1 = [e["t_lift"][0] for e in E if e["t_lift"][0] is not None]
        succ = np.mean([e["success"] for e in E])
        res[name] = dict(n=n, success=float(succ), first_counts={str(k): v for k, v in c.items()}, second=second,
                         far_first_episodes=[e["seed"] for e in E if e["first"] == "moka_pot_1"],
                         completed=d["completed"])
        md.append(f"| {name} | {n}{'' if d['completed'] else ' (running)'} | {succ:.0%} | {c['moka_pot_2']} | "
                  f"{c['moka_pot_1']} | {c['both']} | {c[None]} | {second} | stove-side {np.median(t2) if t2 else '-'} / "
                  f"far {np.median(t1) if t1 else '-'} |")
        # success split by order
    md += ["", "Far-pot-first episodes: " + "; ".join(f"{k}: {v['far_first_episodes'] or 'none'}" for k, v in res.items())]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    json.dump(res, open(out / "summary.json", "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
