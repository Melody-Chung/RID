"""retarget_rl step 1 analysis: shifted-centre DSRL vs plain DSRL vs residual RL (CPU). See DESIGN.md "Step 1".

    analyze experiments.mapper_vs_frs.retarget_rl.analyze_dsrl --run runs/mapper_vs_frs/retarget_rl/dsrl --out runs/mapper_vs_frs/retarget_rl/dsrl_report
    # several runs into one report (an arm in a later run replaces the same arm of an earlier one):
    analyze experiments.mapper_vs_frs.retarget_rl.analyze_dsrl --run runs/mapper_vs_frs/retarget_rl/dsrl,runs/mapper_vs_frs/retarget_rl/dsrl_frs --out ...
"""

import argparse
import json
from pathlib import Path

import numpy as np

LABEL = {"pi0": "pi0 alone", "center_only": "centre only (no RL)", "dsrl": "plain DSRL (original noise, push ≤ 1)",
         "shift_dsrl": "shifted-centre DSRL (proposed)", "residual_rl": "residual RL (same controller)",
         "frs_center": "FRS centre only (no RL)", "frs_dsrl": "FRS-centre DSRL",
         "pfrs_center": "paper FRS, direction commands, no RL", "pfrs_dsrl": "paper FRS + DSRL, direction commands",
         "res_norl": "residual, no RL (hybrid_gripper res_xy)", "frs_paper": "paper FRS, direction commands (direction_commands)",
         "map_dir": "mapper push, direction commands (direction_commands)",
         "res_dir": "residual, direction commands (direction_commands)"}
ORDER = ("pi0", "center_only", "frs_center", "pfrs_center", "dsrl", "shift_dsrl", "frs_dsrl", "pfrs_dsrl", "residual_rl")
COL = {"pi0": "0.5", "center_only": "#9467bd", "dsrl": "#1f77b4", "shift_dsrl": "#d62728", "residual_rl": "#2ca02c",
       "frs_center": "#8c8c00", "frs_dsrl": "#ff7f0e", "pfrs_center": "#17becf", "pfrs_dsrl": "#8c564b"}
CURVES = ("dsrl", "shift_dsrl", "frs_dsrl", "pfrs_dsrl", "residual_rl")
PAIRS = (("frs_center", "center_only"), ("frs_center", "res_norl"), ("frs_dsrl", "frs_center"),
         ("frs_dsrl", "shift_dsrl"), ("pfrs_center", "frs_paper"), ("pfrs_dsrl", "pfrs_center"),
         ("pfrs_dsrl", "map_dir"), ("pfrs_dsrl", "res_dir"), ("pfrs_dsrl", "frs_dsrl"), ("pfrs_dsrl", "shift_dsrl"),
         ("pfrs_dsrl", "dsrl"), ("shift_dsrl", "res_norl"), ("residual_rl", "res_norl"))


def mcnemar(a, b):
    """a, b: {(seed, target): success}. Returns (a only, b only, n shared, exact two-sided McNemar p)."""
    from math import comb
    k = sorted(set(a) & set(b))
    n10 = sum(a[i] and not b[i] for i in k)
    n01 = sum(b[i] and not a[i] for i in k)
    n = n10 + n01
    pv = min(1.0, 2 * sum(comb(n, j) for j in range(min(n10, n01) + 1)) / 2 ** n) if n else 1.0
    return n10, n01, len(k), pv


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def fm(v, d=2):
    return "-" if v is None or not np.isfinite(v) else f"{v:.{d}f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="run folder, or several separated by commas")
    p.add_argument("--out", required=True)
    p.add_argument("--res-norl", default="runs/mapper_vs_frs/hybrid_gripper/full/task46/eval.jsonl",
                   help="hybrid_gripper eval file: its res_xy arm (same controller, no RL) on the same eval episodes")
    p.add_argument("--dir-run", default="runs/mapper_vs_frs/retarget_rl/frs_paper", help="direction_commands output (direction commands, no RL)")
    a = p.parse_args()
    runs, out = [Path(x) for x in a.run.split(",") if x], Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ev, tr, args, sanity, src = {}, {}, {}, {}, {}
    for run in runs:
        for arm in ORDER:
            f = run / arm / "eval.jsonl"
            if f.exists():
                ev[arm], src[arm] = [json.loads(l) for l in open(f)], run.name
                tr.pop(arm, None)
            f = run / arm / "train.jsonl"
            if f.exists():
                tr[arm] = [json.loads(l) for l in open(f)]
        if not args and (run / "args.json").exists():
            args = json.loads((run / "args.json").read_text())
        if (run / "sanity.json").exists():
            sanity.update(json.loads((run / "sanity.json").read_text()))
    L, S = [], dict(sanity=sanity, final={})
    L.append("# retarget_rl step 1: DSRL with a shifted centre (pi0-LIBERO, libero_90 task 46, \"grasp that other object\")\n")
    L.append("pi0 is told to pick up the alphabet soup. The target is one of the other objects (cream cheese, ketchup, "
             "tomato sauce), at its start position (standing in for a VLM). Named lift = that object lifted > 3 cm. "
             f"Eval: initial states {args.get('eval_seeds', '?')} × 3 targets, deterministic actor, fixed noise "
             f"streams. Training: {args.get('train_episodes', '?')} episodes per arm on initial states "
             f"{args.get('train_seeds', '?')}. Typicality |z|²/n over the 7 action dims: 1 ± 0.05 for N(0, I). "
             "OOD share = fraction of steering chunks whose centre was moved (the needed push exceeded the actor's "
             f"range b = {args.get('b', '?')}).\n")
    L.append("Sanity: " + ", ".join(f"{k} {v:.3g}" for k, v in sanity.items()) + "\n")
    if len(runs) > 1:
        L.append("Run folder per arm: " + ", ".join(f"{LABEL[k]}: {v}" for k, v in src.items()) + "\n")
    if any(k.startswith("pfrs") for k in ev):
        L.append("Paper-FRS arms (direction_commands_dsrl.py): the commander and episode of direction_commands.py (per-axis direction "
                 "signs at a fixed speed toward a point 8 cm above the target, silent once arrived; no stop at a gripper "
                 "close; horizon 304 steps). Commanded chunk: the paper's FRS noise (reference = commanded translation, "
                 "rotation 0, gripper 0, padding 0; reverse Euler; noise averaged over the rows) + the actor's b * P(a); "
                 "silent chunk: pi0's noise + b * P(a). Reward as step 1, without the stop at the first close. "
                 "pfrs_center = the actor at 0, which repeats direction_commands's paper-FRS arm (sanity ref_*).\n")
    if any(k.startswith("frs") for k in ev):
        L.append("FRS arms: same gate and actor inputs as the shifted-centre arms; when the push is out of the actor's "
                 "range the centre is FRS (pi0's chunk + the controller's x/y offset, inverted with 10-step reverse "
                 "Euler, padding dims from the original noise) instead of the noise mapper. "
                 "frs_offset_kept / mapper_offset_kept = share of an asked 0.5-unit x/y offset that each centre "
                 "delivers over the first 8 steps (median of 8 noises).\n")
    L.append("## Final eval\n")
    L.append("| method | named lift (95% CI) | median close error (cm) | closes | typicality | OOD share | mean return |")
    L.append("|---|---|---:|---:|---:|---:|---:|")
    for arm in ORDER:
        if arm not in ev:
            continue
        r = ev[arm][-1]
        k = sum(e["named_lift"] for e in r["episodes"])
        lo, hi = wilson(k, r["n"])
        S["final"][arm] = dict(named_lift=r["named_lift"], k=k, n=r["n"], ci=[lo, hi], close_err=r["close_err_median"],
                               typ=r["typ"], ood=r["ood_share"], tag=r["tag"])
        L.append(f"| {LABEL[arm]} ({r['tag']}) | {r['named_lift']:.2f} ({k}/{r['n']}; {lo:.2f}–{hi:.2f}) | "
                 f"{fm(r['close_err_median'], 1)} | {r['closes']}/{r['n']} | {fm(r['typ'])} | {fm(r['ood_share'])} | "
                 f"{fm(r['ret'])} |")
    L.append("")
    L.append("## Eval over training (named lift, n per point)\n")
    tags = sorted({r["tag"] for arm in ev for r in ev[arm] if r["tag"].startswith("ep")}, key=lambda x: int(x[2:]))
    L.append("| method | " + " | ".join(tags) + " |")
    L.append("|---|" + "---|" * len(tags))
    for arm in CURVES:
        if arm in ev:
            d = {r["tag"]: r for r in ev[arm]}
            L.append(f"| {LABEL[arm]} | " + " | ".join(
                f"{d[t]['named_lift']:.2f} ({d[t]['n']})" if t in d else "-" for t in tags) + " |")
    L.append("")
    L.append("## Per target (final eval, named lift)\n")
    targets = sorted({e["target"] for arm in ev for e in ev[arm][-1]["episodes"]})
    L.append("| method | " + " | ".join(targets) + " |")
    L.append("|---|" + "---|" * len(targets))
    for arm in ORDER:
        if arm in ev:
            eps = ev[arm][-1]["episodes"]
            cells = []
            for t in targets:
                x = [e["named_lift"] for e in eps if e["target"] == t]
                cells.append(f"{sum(x)}/{len(x)}" if x else "-")
            L.append(f"| {LABEL[arm]} | " + " | ".join(cells) + " |")
    L.append("")
    # decision
    f = S["final"]
    if all(k in f for k in ("dsrl", "shift_dsrl", "center_only", "residual_rl")):
        def cmp(x, y):
            a_, b_ = f[x], f[y]
            if a_["ci"][0] > b_["ci"][1]:
                return "better (CIs do not overlap)"
            if a_["ci"][1] < b_["ci"][0]:
                return "worse (CIs do not overlap)"
            return f"not separable ({a_['named_lift']:.2f} vs {b_['named_lift']:.2f}, CIs overlap)"
        L.append("## Decision (DESIGN.md rule)\n")
        L.append(f"- shifted-centre DSRL vs plain DSRL: {cmp('shift_dsrl', 'dsrl')}")
        L.append(f"- shifted-centre DSRL vs centre only: {cmp('shift_dsrl', 'center_only')}")
        L.append(f"- shifted-centre DSRL vs residual RL: {cmp('shift_dsrl', 'residual_rl')}")
        if "frs_dsrl" in f:
            L.append(f"- FRS-centre DSRL vs shifted-centre (mapper) DSRL: {cmp('frs_dsrl', 'shift_dsrl')}")
            L.append(f"- FRS-centre DSRL vs plain DSRL: {cmp('frs_dsrl', 'dsrl')}")
        if "frs_center" in f:
            L.append(f"- FRS centre only vs mapper centre only: {cmp('frs_center', 'center_only')}")
        if "pfrs_dsrl" in f:
            L.append(f"- paper FRS + DSRL vs paper FRS alone (both direction commands): {cmp('pfrs_dsrl', 'pfrs_center')}")
            L.append(f"- paper FRS + DSRL vs our FRS + DSRL (target position): {cmp('pfrs_dsrl', 'frs_dsrl')}")
            L.append(f"- paper FRS + DSRL vs plain DSRL: {cmp('pfrs_dsrl', 'dsrl')}")
        L.append("")
        S["decision"] = [x for x in L[L.index("## Decision (DESIGN.md rule)\n") + 1:] if x]
    # paired on the same eval episodes (seed, target), final record of each arm
    succ = {arm: {(e["seed"], e["target"]): bool(e["named_lift"]) for e in rows[-1]["episodes"]} for arm, rows in ev.items()}
    rf = Path(a.res_norl)
    if rf.exists():
        for r in (json.loads(l) for l in open(rf)):
            if r.get("arm") == "res_xy":
                keys = set(next(iter(succ.values()))) if succ else set()
                succ["res_norl"] = {(e["seed"], e["target"]): bool(e["named_lift"]) for e in r["episodes"]
                                    if (e["seed"], e["target"]) in keys}
    for arm in ("frs_paper", "map_dir", "res_dir"):            # direction_commands: same 30 starts, direction commands, no RL
        f = Path(a.dir_run) / f"{arm}.jsonl"
        if f.exists() and succ:
            keys = set(next(iter(succ.values())))
            succ[arm] = {(e["seed"], e["target"]): bool(e["named_lift"]) for e in map(json.loads, open(f))
                         if (e["seed"], e["target"]) in keys}
    rows_p = [(x, y) + mcnemar(succ[x], succ[y]) for x, y in PAIRS if x in succ and y in succ]
    if rows_p:
        L.append("## Paired on the same eval episodes (exact McNemar)\n")
        if "res_norl" in succ:
            L.append(f"residual, no RL = hybrid_gripper res_xy on the same (initial state, target) pairs: "
                     f"{sum(succ['res_norl'].values())}/{len(succ['res_norl'])}.\n")
        L.append("| A | B | A only | B only | shared episodes | p |")
        L.append("|---|---|---:|---:|---:|---:|")
        for x, y, n10, n01, n, pv in rows_p:
            L.append(f"| {LABEL[x]} | {LABEL[y]} | {n10} | {n01} | {n} | {pv:.3f} |")
        L.append("")
        S["paired"] = [dict(a=x, b=y, a_only=n10, b_only=n01, n=n, p=pv) for x, y, n10, n01, n, pv in rows_p]
    (out / "summary.md").write_text("\n".join(L) + "\n")
    (out / "summary.json").write_text(json.dumps(S, indent=1, default=float))
    try:
        figure(ev, tr, out)
    except Exception as e:
        print("figure failed:", e)
    print("\n".join(L))


def figure(ev, tr, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for arm in CURVES:
        if arm in ev:
            xs = [int(r["tag"][2:]) for r in ev[arm] if r["tag"].startswith("ep")]
            ys = [r["named_lift"] for r in ev[arm] if r["tag"].startswith("ep")]
            ax[0].plot(xs, ys, "o-", color=COL[arm], label=LABEL[arm])
    for arm in ("pi0", "center_only", "frs_center", "pfrs_center"):
        if arm in ev:
            ax[0].axhline(ev[arm][-1]["named_lift"], color=COL[arm], ls="--", label=LABEL[arm])
    ax[0].set(xlabel="training episodes", ylabel="eval named-object lift rate", ylim=(-0.03, 1.03),
              title="(a) eval (30 episodes per point)")
    ax[0].legend(fontsize=7)
    for arm, rows in tr.items():
        y = np.array([e["named_lift"] for e in rows], float)
        if len(y) >= 10:
            k = 50
            r = np.convolve(y, np.ones(k) / k, mode="valid") if len(y) >= k else np.cumsum(y) / np.arange(1, len(y) + 1)
            ax[1].plot(np.arange(len(r)) + (k if len(y) >= k else 1), r, color=COL[arm], label=LABEL[arm])
    ax[1].set(xlabel="training episodes", ylabel="named lift, rolling mean of 50", ylim=(-0.03, 1.03),
              title="(b) training (stochastic actor)")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig_dsrl.png", dpi=110)


if __name__ == "__main__":
    main()
