"""subtask_order step 0 analysis (CPU): which object is picked first, per initial state and task, per model.

    python -m experiments.policy_modes.subtask_order.analyze --runs runs/policy_modes/subtask_order/order/pi0,runs/policy_modes/subtask_order/order/pi05 --out runs/policy_modes/subtask_order/order/report
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

MIN_MINORITY = 2          # of 8 streams: "both orders, minority share >= 2/8"
NAMED_FIRST = {0: "alphabet_soup_1", 1: "cream_cheese_1", 7: "alphabet_soup_1", 8: "moka_pot_1",
               4: "porcelain_mug_1", 6: "porcelain_mug_1"}
PRETTY = {"alphabet_soup_1": "soup", "tomato_sauce_1": "tomato sauce", "cream_cheese_1": "cream cheese",
          "butter_1": "butter", "moka_pot_1": "moka pot 1", "moka_pot_2": "moka pot 2",
          "porcelain_mug_1": "white mug", "white_yellow_mug_1": "yellow-white mug",
          "chocolate_pudding_1": "pudding"}
MODEL_COLOR = {"pi0_libero": "#257de0", "pi05_libero": "#f47230"}
MODEL_NAME = {"pi0_libero": "pi0", "pi05_libero": "pi0.5"}


def load(run):
    rows, sanity = [], {}
    for d in sorted(Path(run).glob("libero_10_*")):
        if (d / "episodes.jsonl").exists():
            rows += [json.loads(x) for x in open(d / "episodes.jsonl")]
        if (d / "sanity.json").exists():
            sanity[d.name] = json.loads((d / "sanity.json").read_text())
    return rows, sanity


def per_task(rows):
    """task -> dict of per-state counts and task-level numbers."""
    out = {}
    for t in sorted({r["task"] for r in rows}):
        rs = [r for r in rows if r["task"] == t]
        objs = rs[0]["objects"]
        states = {}
        for s in sorted({r["seed"] for r in rs}):
            v = [r for r in rs if r["seed"] == s]
            c = Counter(r["first_lift"] for r in v if r["first_lift"])
            k = [c.get(o, 0) for o in objs]
            n_lift = sum(k)
            states[s] = dict(counts=dict(zip(objs, k)), none=len(v) - n_lift, n=len(v),
                             success=sum(r["success"] for r in v), both=sum(x > 0 for x in k) >= 2,
                             minority=min(k) / n_lift if n_lift else None,
                             strong=sum(x > 0 for x in k) >= 2 and min(k) >= MIN_MINORITY)
        lifted = [r["first_lift"] for r in rs if r["first_lift"]]
        appr = [r["first_approach"] for r in rs if r["first_approach"]]
        named = NAMED_FIRST.get(t)
        out[t] = dict(language=rs[0]["language"], objects=objs, states=states, n_states=len(states), n=len(rs),
                      both=sum(v["both"] for v in states.values()), strong=sum(v["strong"] for v in states.values()),
                      first_lift=dict(Counter(lifted)), no_lift=len(rs) - len(lifted),
                      first_approach=dict(Counter(appr)),
                      named_first_share=(float(np.mean([x == named for x in lifted])) if lifted and named else None),
                      success=float(np.mean([r["success"] for r in rs])),
                      lift_approach_agree=float(np.mean([r["first_lift"] == r["first_approach"] for r in rs
                                                         if r["first_lift"] and r["first_approach"]]))
                      if any(r["first_lift"] and r["first_approach"] for r in rs) else None)
    return out


def verdict(T):
    n = sum(v["n_states"] for v in T.values())
    both = sum(v["both"] for v in T.values())
    go = [t for t, v in T.items() if v["strong"] >= 0.25 * v["n_states"]]
    if go:
        return f"CONTINUE to step 1 on task(s) {go} (>= 25 % of states with both orders, minority >= 2/8)"
    if both <= 0.10 * n:
        return f"STOP: {both}/{n} initial states show both orders (<= 10 %)"
    return f"IN BETWEEN: {both}/{n} states show both orders; add 16 streams on the closest tasks"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True, help="comma-separated run dirs (one per model)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise SystemExit(f"{out}/summary.json exists; use a new --out")
    models, sanity = {}, {}
    for run in [x for x in a.runs.split(",") if x]:
        rows, san = load(run)
        if rows:
            models[rows[0]["model"]] = per_task(rows)
            sanity[rows[0]["model"]] = san

    L = ["# subtask_order step 0: which object does the policy pick first on order-free libero_10 tasks?", "",
         "pi0-LIBERO / pi0.5-LIBERO alone, re-planning every 8 steps; 8 noise streams per initial state. "
         "First lift = first movable object raised > 3 cm. Both orders = at least one stream picks each object "
         "first; strong = the rarer object is picked first in >= 2 of 8 streams.", ""]
    for m, T in models.items():
        L += [f"## {MODEL_NAME.get(m, m)}", "", f"**Decision rule**: {verdict(T)}.", "",
              "| task | objects (named first → second) | states with both orders | strong (minority ≥ 2/8) | "
              "first lift, pooled | no lift | follows the sentence order | first approach = first lift | success |",
              "|---|---|---:|---:|---|---:|---:|---:|---:|"]
        for t, v in T.items():
            named = NAMED_FIRST.get(t)
            objs = sorted(v["objects"], key=lambda o: o != named)
            fl = ", ".join(f"{PRETTY.get(o, o)} {v['first_lift'].get(o, 0)}" for o in objs)
            ns = "-" if v["named_first_share"] is None else f"{v['named_first_share']:.2f}"
            la = "-" if v["lift_approach_agree"] is None else f"{v['lift_approach_agree']:.2f}"
            L.append(f"| {t} | {' → '.join(PRETTY.get(o, o) for o in objs)} | {v['both']}/{v['n_states']} | "
                     f"{v['strong']}/{v['n_states']} | {fl} | {v['no_lift']}/{v['n']} | {ns} | {la} | "
                     f"{v['success']:.2f} |")
        L += ["", "Per initial state (first lifts per object of 8 streams, named-first object first; '·' = no lift):", ""]
        for t, v in T.items():
            named = NAMED_FIRST.get(t)
            objs = sorted(v["objects"], key=lambda o: o != named)
            cells = [f"{s - 100}: " + "/".join(str(st["counts"][o]) for o in objs) + (f"·{st['none']}" if st["none"] else "")
                     for s, st in v["states"].items()]
            L.append(f"- task {t}: " + "  ".join(cells))
        L.append("")
    L += ["## Sanity", ""]
    for m, san in sanity.items():
        for k, v in san.items():
            L.append(f"- {MODEL_NAME.get(m, m)} {k}: same noise twice {v['determinism']:.3g}, batched decoder vs backend "
                     f"{v['batched_vs_single']:.3g}; objects {v['objects']}")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    (out / "summary.json").write_text(json.dumps(dict(
        models={m: {str(t): dict(v, states={str(s): st for s, st in v["states"].items()}) for t, v in T.items()}
                for m, T in models.items()},
        verdict={m: verdict(T) for m, T in models.items()}, sanity=sanity), indent=1))

    # figure: per task, share of initial states with both orders, per model (one bar per model)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#9c9c9c", "xtick.color": "#555555", "ytick.color": "#555555"})
    tasks = sorted({t for T in models.values() for t in T})
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    w = 0.8 / max(1, len(models))
    for i, (m, T) in enumerate(models.items()):
        xs = np.arange(len(tasks)) + (i - (len(models) - 1) / 2) * w
        ys = [T[t]["both"] / T[t]["n_states"] if t in T else np.nan for t in tasks]
        ax.bar(xs, ys, w * 0.9, color=MODEL_COLOR.get(m, "#888888"), label=MODEL_NAME.get(m, m), zorder=2)
        for x, t in zip(xs, tasks):
            if t in T:
                y = T[t]["both"] / T[t]["n_states"]
                ax.text(x, y + 0.015, f"{T[t]['both']}/{T[t]['n_states']}", ha="center", va="bottom", fontsize=7,
                        color="#555555")
    ax.axhline(0.25, color="#9c9c9c", lw=1, ls="--", zorder=1)
    ax.text(len(tasks) - 0.5, 0.26, "step-1 threshold (strong)", ha="right", va="bottom", fontsize=7, color="#777777")
    ax.set_xticks(range(len(tasks)), [f"task {t}" for t in tasks])
    ax.set_ylim(0, 1.08)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_ylabel("initial states with both orders")
    ax.grid(axis="y", color="#e6e6e6", zorder=0)
    if len(models) > 1:
        ax.legend(frameon=False, fontsize=8, ncol=len(models), loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(out / "fig_orders.png", dpi=150)
    plt.close(fig)
    print("\n".join(L))
    print("===== subtask_order analyze wrote", out)


if __name__ == "__main__":
    main()
