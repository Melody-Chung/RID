"""retarget_rl step 2 analysis: zero-shot transfer of the step-1 policies (covered vs uncovered targets).

    python -m experiments.mapper_vs_frs.retarget_rl.analyze_transfer --run runs/mapper_vs_frs/retarget_rl/transfer --out runs/mapper_vs_frs/retarget_rl/transfer_report
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

ORDER = ("pi0", "center_only", "dsrl", "shift_dsrl", "residual_rl")
LABEL = dict(pi0="pi0 alone", center_only="centre only (no RL)", dsrl="plain DSRL",
             shift_dsrl="shifted-centre DSRL", residual_rl="residual RL (b_res 0.13)")
SCENE = {t: 1 for t in range(46, 50)} | {t: 2 for t in range(50, 55)} | {t: 3 for t in range(55, 60)}
TRAIN_TASK = 46


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def cell(eps):
    k, n = sum(e["named_lift"] for e in eps), len(eps)
    if n == 0:
        return "-"
    lo, hi = wilson(k, n)
    return f"{k}/{n} ({k / n:.2f}; {lo:.2f}–{hi:.2f})"


def paired(a, b):
    ka = {(e["task"], e["seed"], e["target"]): e["named_lift"] for e in a}
    kb = {(e["task"], e["seed"], e["target"]): e["named_lift"] for e in b}
    keys = sorted(set(ka) & set(kb))
    x = np.array([ka[k] for k in keys], float)
    y = np.array([kb[k] for k in keys], float)
    n10, n01 = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
    p = stats.binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    rng = np.random.default_rng(0)
    bs = [(x[i] - y[i]).mean() for i in (rng.integers(0, len(x), len(x)) for _ in range(10000))] if len(x) else [0]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(n=len(keys), diff=float((x - y).mean()) if len(x) else float("nan"), ci=[float(lo), float(hi)],
                only_a=n10, only_b=n01, p=float(p))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    eps = {arm: [] for arm in ORDER}
    cov = {}
    for tdir in sorted(run.glob("task*"), key=lambda d: int(d.name[4:])):
        tid = int(tdir.name[4:])
        if (tdir / "coverage.json").exists():
            cov[tid] = json.loads((tdir / "coverage.json").read_text())
        if (tdir / "eval.jsonl").exists():
            for l in open(tdir / "eval.jsonl"):
                r = json.loads(l)
                eps[r["arm"]] += r["episodes"]
    arms = [x for x in ORDER if eps[x]]
    new = {arm: [e for e in eps[arm] if e["task"] != TRAIN_TASK] for arm in arms}
    L, S = [], dict(arms={}, paired={}, coverage={})
    L.append("# retarget_rl step 2: zero-shot transfer of the task-46 policies to libero_90 46–59\n")
    L.append("Actors trained on task 46 only (step 1), loaded without retraining. Target = an object the DSRL was "
             "trained on (cream cheese, ketchup, tomato sauce) that the instruction does not name. **Covered** = its start "
             "displacement from the hand is within 3 cm of a step-1 training episode with the same object (fixed before "
             "the transfer episodes). Named lift = that object lifted > 3 cm. Eval seeds 140–149. Brackets: Wilson 95 %.\n")

    L.append("## Coverage per task\n")
    L.append("| task | scene | instruction | targets | covered |")
    L.append("|---|---:|---|---:|---:|")
    for tid, c in cov.items():
        rows = c["rows"]
        nc = sum(r["covered"] for r in rows)
        S["coverage"][tid] = dict(targets=len(rows), covered=nc)
        L.append(f"| {tid} | {SCENE.get(tid, '?')} | {c['language']} | {len(rows)} | {nc} |")
    L.append("")

    L.append("## Named lift\n")
    L.append("| method | task 46 (training task, eval seeds) | new tasks, covered | new tasks, uncovered |")
    L.append("|---|---|---|---|")
    for arm in arms:
        t46 = [e for e in eps[arm] if e["task"] == TRAIN_TASK]
        c = [e for e in new[arm] if e["covered"]]
        u = [e for e in new[arm] if not e["covered"]]
        S["arms"][arm] = dict(t46=[sum(e["named_lift"] for e in t46), len(t46)],
                              covered=[sum(e["named_lift"] for e in c), len(c)],
                              uncovered=[sum(e["named_lift"] for e in u), len(u)])
        L.append(f"| {LABEL[arm]} | {cell(t46)} | {cell(c)} | {cell(u)} |")
    L.append("")

    L.append("## New tasks, covered targets, by scene\n")
    scenes = sorted({SCENE[e["task"]] for arm in arms for e in new[arm]})
    L.append("| method | " + " | ".join(f"scene {s}" for s in scenes) + " |")
    L.append("|---|" + "---|" * len(scenes))
    for arm in arms:
        L.append(f"| {LABEL[arm]} | " + " | ".join(
            cell([e for e in new[arm] if e["covered"] and SCENE[e["task"]] == s]) for s in scenes) + " |")
    L.append("")

    L.append("## New tasks, covered targets, by object\n")
    objs = sorted({e["target"] for arm in arms for e in new[arm]})
    L.append("| method | " + " | ".join(objs) + " |")
    L.append("|---|" + "---|" * len(objs))
    for arm in arms:
        L.append(f"| {LABEL[arm]} | " + " | ".join(
            cell([e for e in new[arm] if e["covered"] and e["target"] == o]) for o in objs) + " |")
    L.append("")

    L.append("## Paired comparisons (same episodes: task, seed, target, noise stream)\n")
    L.append("| comparison | set | n | difference [95% CI] | only first succeeds | only second succeeds | p (exact) |")
    L.append("|---|---|---:|---|---:|---:|---:|")
    for x, y in (("shift_dsrl", "residual_rl"), ("shift_dsrl", "center_only"), ("shift_dsrl", "dsrl"),
                 ("center_only", "residual_rl")):
        if x not in arms or y not in arms:
            continue
        for lab, f in (("new, covered", lambda e: e["covered"]), ("new, uncovered", lambda e: not e["covered"])):
            r = paired([e for e in new[x] if f(e)], [e for e in new[y] if f(e)])
            S["paired"][f"{x}-{y} {lab}"] = r
            if r["n"]:
                L.append(f"| {LABEL[x]} − {LABEL[y]} | {lab} | {r['n']} | {r['diff']:+.2f} [{r['ci'][0]:+.2f}, "
                         f"{r['ci'][1]:+.2f}] | {r['only_a']} | {r['only_b']} | {r['p']:.3f} |")
    L.append("")

    L.append("## Decision (DESIGN.md, step 2)\n")
    if "shift_dsrl" in S["arms"]:
        k, n = S["arms"]["shift_dsrl"]["covered"]
        lo, hi = wilson(k, n)
        L.append(f"- Shifted-centre DSRL on covered new targets: {k}/{n} ({k / max(n, 1):.2f}; {lo:.2f}–{hi:.2f}); "
                 f"the step-1 bar is 0.66 (lower end of its step-1 interval).")
        r = S["paired"].get("shift_dsrl-center_only new, covered")
        if r and r["n"]:
            L.append(f"- RL part vs centre only (paired): {r['only_a']} vs {r['only_b']}, p = {r['p']:.3f}. "
                     + ("The RL part transfers." if r["p"] < 0.05 and r["diff"] > 0 else
                        "No evidence that the RL part adds anything; what transfers is the mapper centre."))
        r = S["paired"].get("shift_dsrl-residual_rl new, covered")
        if r and r["n"]:
            L.append(f"- vs residual RL (paired): {r['only_a']} vs {r['only_b']}, p = {r['p']:.3f}.")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    (out / "summary.json").write_text(json.dumps(S, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 3.6))
    w = 0.27
    for j, (key, lab, col) in enumerate((("t46", "task 46 (trained)", "#9aa5b1"), ("covered", "new, covered", "#2f6db5"),
                                         ("uncovered", "new, uncovered", "#e39b3b"))):
        ys, errs = [], [[], []]
        for arm in arms:
            k, n = S["arms"][arm][key]
            pr = k / n if n else np.nan
            lo, hi = wilson(k, n)
            ys.append(pr)
            errs[0].append(pr - lo if n else 0)
            errs[1].append(hi - pr if n else 0)
        ax.bar(np.arange(len(arms)) + (j - 1) * w, ys, w, yerr=errs, capsize=2, label=lab, color=col)
    ax.set_xticks(np.arange(len(arms)), [LABEL[x] for x in arms], fontsize=8)
    ax.set_ylabel("named lift")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("retarget_rl step 2: zero-shot transfer (Wilson 95 %)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig_transfer.png", dpi=150)
    print("\n".join(L))


if __name__ == "__main__":
    main()
