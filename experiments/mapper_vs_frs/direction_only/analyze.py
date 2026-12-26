"""direction_only analysis: steering with a direction only.

    python -m experiments.mapper_vs_frs.direction_only.analyze --run runs/mapper_vs_frs/direction_only/full --out runs/mapper_vs_frs/direction_only/report
"""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.mapper_vs_frs.retarget_rl.analyze_transfer import cell, paired, wilson

OBJ = ("cream_cheese_1", "ketchup_1", "tomato_sauce_1")


def label(name):
    base, _, s = name.rpartition("_s")
    if not base:
        return "pi0 alone"
    t = dict(centre_only="noise centre, no RL", residual="action residual, no RL", shift_dsrl="**shift DSRL**",
             residual_rl="**residual RL**")[base]
    return f"{t}, s = {s}"


def is_noise(name):
    return name.startswith(("centre_only", "shift_dsrl"))


def med(x):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return f"{np.median(x):.1f}" if x else "-"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    final, curve = {}, {}
    for f in sorted(run.glob("*/eval.jsonl")):
        name = f.parent.name
        for l in open(f):
            r = json.loads(l)
            for e in r["episodes"]:
                e["task"] = 46
            if r["tag"] == "final":
                final[name] = r["episodes"]
            else:
                curve.setdefault(name, []).append((int(r["tag"][2:]), r["named_lift"], r["n"]))
    order = ["pi0"] + sorted([n for n in final if n.startswith("centre_only")]) + \
            sorted([n for n in final if n.startswith("residual_s")]) + \
            sorted([n for n in final if n.startswith("shift_dsrl")]) + sorted([n for n in final if n.startswith("residual_rl")])
    order = [n for n in order if n in final]
    san = json.loads((run / "sanity.json").read_text()) if (run / "sanity.json").exists() else {}
    L = ["# direction_only: steering with a direction only (no positions, no controller)", "",
         f"Run `{run}`. Task 46; target = another object; success = it is lifted > 3 cm. The planner gives one "
         "direction per episode, no distance; push u = s · direction every chunk. RL actors see no positions; "
         "reward is sparse (lift only).", "",
         "Commands (seed 100): " + "; ".join(f"{k}: {v['cmd']} ({v['dist_cm']} cm from the instructed object)"
                                             for k, v in san.get("commands", {}).items()), "",
         "## Named lift, final evaluation (Wilson 95 % CI)", "",
         "| arm | all | " + " | ".join(OBJ) + " | close error (cm, median) | steering chunks (median) | typicality |z|²/n |",
         "|---|---|" + "---|" * len(OBJ) + "---:|---:|---:|"]
    S = {}
    for n in order:
        E = final[n]
        k = sum(e["named_lift"] for e in E)
        S[n] = dict(k=k, n=len(E), rate=k / len(E), ci=list(wilson(k, len(E))))
        L.append(f"| {label(n)} | {cell(E)} | " + " | ".join(cell([e for e in E if e["target"] == o]) for o in OBJ) +
                 f" | {med([e['close']['err'] for e in E if e['close']])} | {med([e['steer_chunks'] for e in E])} | "
                 f"{med([e['typ'] for e in E])} |")
    if curve:
        L += ["", "## RL training curves (named lift on seeds 140–149, n = 30 per point)", "",
              "| arm | " + " | ".join(f"ep {t}" for t, _, _ in sorted(next(iter(curve.values())))) + " |",
              "|---|" + "---:|" * len(next(iter(curve.values())))]
        for n, c in curve.items():
            L.append(f"| {label(n)} | " + " | ".join(f"{v:.2f}" for _, v, _ in sorted(c)) + " |")

    pairs = []
    for rl, ctl in (("shift_dsrl", "centre_only"), ("residual_rl", "residual")):
        for n in order:
            if n.startswith(rl + "_s"):
                c = f"{ctl}_s{n.rpartition('_s')[2]}"
                if c in final:
                    pairs.append((n, c))
    rls = [n for n in order if n.startswith(("shift_dsrl", "residual_rl"))]
    if len(rls) == 2:
        pairs.append((rls[0], rls[1]))
    noise = [n for n in order if is_noise(n)]
    action = [n for n in order if n != "pi0" and not is_noise(n)]
    bn = max(noise, key=lambda n: S[n]["rate"], default=None)
    ba = max(action, key=lambda n: S[n]["rate"], default=None)
    if bn and ba:
        pairs.append((bn, ba))
    L += ["", "## Paired comparisons (same seed, target, noise stream)", "",
          "| A | B | n | A − B | 95 % CI | only A | only B | McNemar p |", "|---|---|---:|---:|---|---:|---:|---:|"]
    P = []
    for x, y in pairs:
        r = paired(final[x], final[y])
        P.append(dict(a=x, b=y, **r))
        L.append(f"| {label(x)} | {label(y)} | {r['n']} | {r['diff']:+.2f} | [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}] | "
                 f"{r['only_a']} | {r['only_b']} | {r['p']:.3g} |")
    L += ["", f"Best noise arm: {label(bn) if bn else '-'}; best action arm: {label(ba) if ba else '-'}."]
    (out / "summary.md").write_text("\n".join(L) + "\n")
    (out / "summary.json").write_text(json.dumps(dict(arms=S, paired=P, curves=curve), indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    ys = np.arange(len(order))[::-1]
    col = ["#7f7f7f" if n == "pi0" else ("#4f81bd" if is_noise(n) else "#9bbb59") for n in order]
    err = np.array([[S[n]["rate"] - S[n]["ci"][0], S[n]["ci"][1] - S[n]["rate"]] for n in order]).T
    ax[0].barh(ys, [S[n]["rate"] for n in order], xerr=err, color=col)
    ax[0].set_yticks(ys, [label(n).replace("**", "") for n in order], fontsize=8)
    ax[0].set_xlim(0, 1)
    ax[0].set_xlabel("named lift, 90 episodes (95 % CI)")
    ax[0].set_title("blue: noise route, green: action route")
    for n, c in curve.items():
        c = sorted(c)
        ax[1].plot([t for t, _, _ in c], [v for _, v, _ in c], "o-", label=label(n).replace("**", ""),
                   color="#4f81bd" if is_noise(n) else "#9bbb59")
    ax[1].set_ylim(0, 1)
    ax[1].set_xlabel("training episodes")
    ax[1].set_ylabel("named lift (n = 30)")
    ax[1].set_title("RL training (sparse reward, no positions)")
    if curve:
        ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_direction.png", dpi=130)
    print("\n".join(L))
    print("===== direction_only analyzed", out)


if __name__ == "__main__":
    main()
