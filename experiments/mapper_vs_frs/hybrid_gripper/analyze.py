"""hybrid_gripper analysis: hybrid steering (position by residual, gripper by noise) vs noise-only and action-only arms.

    python -m experiments.mapper_vs_frs.hybrid_gripper.analyze --run runs/mapper_vs_frs/hybrid_gripper/full --out runs/mapper_vs_frs/hybrid_gripper/report
"""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.mapper_vs_frs.retarget_rl.analyze_transfer import cell, paired, wilson

ORDER = ("centre_only", "centre_gnoise", "centre_gres", "shift_dsrl",
         "res_xy", "res_gres", "residual_rl", "res_gnoise", "res_gnoise_close")
LABEL = dict(centre_only="noise xy, pi0 gripper (retarget_rl centre only)", centre_gnoise="noise xy, noise gripper",
             centre_gres="noise xy, action gripper", shift_dsrl="shift DSRL (retarget_rl RL, noise)",
             res_xy="action xy, pi0 gripper", res_gres="action xy, action gripper",
             residual_rl="residual RL (retarget_rl RL, action)", res_gnoise="**action xy, noise gripper (hybrid)**",
             res_gnoise_close="action xy, noise gripper, near push only")
NOISE_ONLY = ("centre_only", "centre_gnoise", "shift_dsrl")
ACTION_ONLY = ("res_xy", "res_gres", "residual_rl")
HYB = "res_gnoise"
OBJ = ("cream_cheese_1", "ketchup_1", "tomato_sauce_1")


def failure(e):
    if e["named_lift"]:
        return "lifted"
    if e["close"] is None:
        return "never closed"
    if e["lifted"] is not None:
        return "other object lifted"
    return "closed > 5 cm" if e["close"]["err"] > 5 else "closed ≤ 5 cm, nothing lifted"


FAILS = ("lifted", "closed ≤ 5 cm, nothing lifted", "closed > 5 cm", "never closed", "other object lifted")


def med(x):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return f"{np.median(x):.1f}" if x else "-"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--retarget-rl", default="runs/mapper_vs_frs/retarget_rl/transfer", help="for the reproduction check")
    a = p.parse_args()
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    eps = {}
    for f in sorted(run.glob("task*/eval.jsonl")):
        for l in open(f):
            r = json.loads(l)
            eps.setdefault(r["arm"], []).extend(r["episodes"])
    arms = [x for x in ORDER if x in eps]
    tasks = sorted({e["task"] for x in arms for e in eps[x]})
    L = ["# hybrid_gripper: position by action residual, gripper by noise", "",
         f"Run `{run}`. Success = the named object (not the instructed one) lifted > 3 cm. Tasks {tasks}; "
         "all arms see the same (seed, object, noise stream).", ""]

    L += ["## Named lift (Wilson 95 % CI)", "", "| arm | all | " + " | ".join(f"task {t}" for t in tasks) + " |",
          "|---|---|" + "---|" * len(tasks)]
    S = {}
    for x in arms:
        k, n = sum(e["named_lift"] for e in eps[x]), len(eps[x])
        S[x] = dict(k=k, n=n, rate=k / n, ci=list(wilson(k, n)))
        L.append(f"| {LABEL[x]} | {cell(eps[x])} | " +
                 " | ".join(cell([e for e in eps[x] if e["task"] == t]) for t in tasks) + " |")
    L += ["", "## By object (all tasks)", "", "| arm | " + " | ".join(OBJ) + " |", "|---|" + "---|" * len(OBJ)]
    for x in arms:
        L.append(f"| {LABEL[x]} | " + " | ".join(cell([e for e in eps[x] if e["target"] == o]) for o in OBJ) + " |")

    L += ["", "## How episodes end", "",
          "| arm | " + " | ".join(FAILS) + " | close xy error (cm, median) | hand height above object at close (cm, median) "
          "| typicality |z|²/n |", "|---|" + "---:|" * (len(FAILS) + 3)]
    for x in arms:
        c = [failure(e) for e in eps[x]]
        errs = [e["close"]["err"] for e in eps[x] if e["close"]]
        dzs = [e["close"].get("dz") for e in eps[x] if e["close"]]
        L.append(f"| {LABEL[x]} | " + " | ".join(str(c.count(f)) for f in FAILS) +
                 f" | {med(errs)} | {med(dzs)} | {med([e['typ'] for e in eps[x]])} |")
        S[x]["ends"] = {f: c.count(f) for f in FAILS}

    L += ["", f"## Paired comparisons with the hybrid (`{HYB}`)", "",
          "| other arm | n | hybrid − other | 95 % CI (bootstrap) | only hybrid | only other | McNemar p |",
          "|---|---:|---:|---|---:|---:|---:|"]
    P = {}
    if HYB in eps:
        for x in arms:
            if x == HYB:
                continue
            r = paired(eps[HYB], eps[x])
            P[x] = r
            L.append(f"| {LABEL[x]} | {r['n']} | {r['diff']:+.2f} | [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}] | "
                     f"{r['only_a']} | {r['only_b']} | {r['p']:.3g} |")
        bn = max((x for x in NOISE_ONLY if x in S), key=lambda x: S[x]["rate"], default=None)
        ba = max((x for x in ACTION_ONLY if x in S), key=lambda x: S[x]["rate"], default=None)
        ok = [b is not None and P[b]["diff"] > 0 and P[b]["p"] < 0.05 for b in (bn, ba)]
        L += ["", "## Decision", "",
              f"- Best noise-only arm: {LABEL.get(bn)} ({S[bn]['k']}/{S[bn]['n']}); hybrid {S[HYB]['k']}/{S[HYB]['n']}, "
              f"paired p = {P[bn]['p']:.3g}." if bn else "- No noise-only arm.",
              f"- Best action-only arm: {LABEL.get(ba)} ({S[ba]['k']}/{S[ba]['n']}); paired p = {P[ba]['p']:.3g}."
              if ba else "- No action-only arm.",
              "- **The hybrid beats both.**" if all(ok) else "- **The hybrid does not beat both** (rule: paired p < 0.05 "
              "against each)."]
        if "res_gres" in P:
            L.append(f"- Gripper through the noise vs through the action, both with action xy: "
                     f"{P['res_gres']['diff']:+.2f} (p = {P['res_gres']['p']:.3g}).")

    # reproduction check against retarget_rl's transfer run (same seeds / noise stream)
    rep = []
    e27 = {}
    for f in Path(a.retarget_rl).glob("task*/eval.jsonl"):
        for l in open(f):
            r = json.loads(l)
            for e in r["episodes"]:
                arm = "centre_only" if r["arm"] == "center_only" else r["arm"]
                e27[(arm, e["task"], e["seed"], e["target"])] = e
    for x in ("centre_only", "shift_dsrl", "residual_rl"):
        for e in eps.get(x, []):
            o = e27.get((x, e["task"], e["seed"], e["target"]))
            if o is not None:
                c0, c1 = o["close"], e["close"]
                same_close = (c0 is None and c1 is None) or (c0 is not None and c1 is not None and
                                                             np.linalg.norm(np.subtract(c0["xy"], c1["xy"])) < 0.5)
                rep.append((x, o["named_lift"] == e["named_lift"], same_close))
    L += ["", "## Reproduction of retarget_rl (same episodes)", "", "| arm | n | same lift | close point within 0.5 cm |", "|---|---:|---:|---:|"]
    for x in ("centre_only", "shift_dsrl", "residual_rl"):
        r = [v for v in rep if v[0] == x]
        if r:
            L.append(f"| {x} | {len(r)} | {np.mean([v[1] for v in r]):.2f} | {np.mean([v[2] for v in r]):.2f} |")

    (out / "summary.md").write_text("\n".join(L) + "\n")
    (out / "summary.json").write_text(json.dumps(dict(arms=S, paired=P), indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    ys = np.arange(len(arms))[::-1]
    col = ["#c0504d" if x == HYB else ("#4f81bd" if x in ("centre_only", "centre_gnoise", "centre_gres", "shift_dsrl")
                                       else "#9bbb59") for x in arms]
    r_ = [S[x]["rate"] for x in arms]
    err = np.array([[S[x]["rate"] - S[x]["ci"][0], S[x]["ci"][1] - S[x]["rate"]] for x in arms]).T
    ax[0].barh(ys, r_, xerr=err, color=col)
    ax[0].set_yticks(ys, [LABEL[x].replace("**", "") for x in arms], fontsize=8)
    ax[0].set_xlim(0, 1)
    ax[0].set_xlabel("named lift (95 % CI)")
    ax[0].set_title("blue: xy by noise, green: xy by action, red: hybrid")
    left = np.zeros(len(arms))
    for f, c in zip(FAILS, ("#4caf50", "#ff9800", "#f44336", "#9e9e9e", "#795548")):
        v = np.array([S[x]["ends"][f] / S[x]["n"] for x in arms])
        ax[1].barh(ys, v, left=left, color=c, label=f)
        left += v
    ax[1].set_yticks(ys, [])
    ax[1].set_xlim(0, 1)
    ax[1].set_xlabel("share of episodes")
    ax[1].legend(fontsize=7, loc="lower right")
    ax[1].set_title("how episodes end")
    fig.tight_layout()
    fig.savefig(out / "fig_hybrid.png", dpi=130)
    print("\n".join(L))
    print("===== hybrid_gripper analyzed", out)


if __name__ == "__main__":
    main()
