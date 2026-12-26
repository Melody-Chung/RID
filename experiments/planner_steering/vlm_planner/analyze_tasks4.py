"""vlm_planner, four tasks (see DESIGN_four_tasks.md): success of pi0 alone / Astra + noise / Astra + residual per task, and pooled.

    python -m experiments.planner_steering.vlm_planner.analyze_tasks4 --out runs/planner_steering/vlm_planner/tasks4_report"""
import argparse
import json
from pathlib import Path

from experiments.planner_steering.vlm_planner.analyze_n50 import ARMS, episodes, load as load_46, mcnemar, wilson

TASKS = dict(obj_0=("LIBERO-Object: soup -> basket", "seen"), obj_4=("LIBERO-Object: ketchup -> basket", "seen"),
             l10_8=("LIBERO-10: two moka pots -> stove", "seen"),
             l10_6=("LIBERO-10: mug on plate, pudding beside it", "seen"), l90_46=("LIBERO-90: soup -> basket", "unseen"),
             l90_58=("LIBERO-90: ketchup -> tray", "unseen"),
             goal_8=("LIBERO-Goal: bowl -> plate, stopped early", "seen"))
NOT_POOLED = ("goal_8",)     # replaced by obj_4 before it was finished (DESIGN_four_tasks.md): own row, not in the pooled tests
PAIRS = (("noise", "pi0"), ("residual", "pi0"), ("residual", "noise"))


def load(root):
    """task -> arm -> {seed: episode}; tasks without data are left out (stopped_* blocks are not read)."""
    D = {}
    for t in TASKS:
        if t == "l90_46":
            E = load_46(root)
        else:
            E = {a: {} for a in ARMS}
            for a in ARMS:
                for f in sorted((root / "tasks4").glob(f"{t}_{a}_s???/*/episodes.jsonl")):
                    E[a].update(episodes(f))
        if any(E.values()):
            D[t] = E
    return D


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="runs/planner_steering/vlm_planner")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    if (out / "summary.json").exists():
        raise SystemExit(f"{out}/summary.json exists; use a new --out")
    R, pooled = {}, {k: [0, 0] for k in PAIRS}
    md = ["# vlm_planner, four tasks: Astra live, success per task", "",
          "| task | n | pi0 alone | Astra + noise | Astra + residual | noise vs pi0: p | residual vs pi0: p | residual vs noise: only residual / only noise, p |",
          "|---|---:|---|---|---|---:|---:|---|"]
    for t, E in load(Path(a.root)).items():
        S = sorted(set.intersection(*(set(v) for v in E.values())))
        if not S:
            continue
        r = dict(label=TASKS[t][0], kind=TASKS[t][1], n=len(S), arms={}, paired={})
        for arm in ARMS:
            ok = [s for s in S if E[arm][s]["success"]]
            st = sorted(E[arm][s]["steps"] for s in ok)
            r["arms"][arm] = dict(k=len(ok), n=len(S), ci=wilson(len(ok), len(S)), median_steps=st[len(st) // 2] if st else None,
                                  calls=sum(E[arm][s]["llm_calls"] for s in S) / len(S) if arm != "pi0" else 0,
                                  failed=[s for s in S if s not in ok])
        for x, y in PAIRS:
            b = sum(E[x][s]["success"] and not E[y][s]["success"] for s in S)
            c = sum(E[y][s]["success"] and not E[x][s]["success"] for s in S)
            if t not in NOT_POOLED:
                pooled[x, y][0] += b
                pooled[x, y][1] += c
            r["paired"][f"{x}-{y}"] = dict(only_first=b, only_second=c, p=mcnemar(b, c))
        R[t] = r
        A, P = r["arms"], r["paired"]
        rate = lambda v: f"{v['k']}/{v['n']} = {v['k'] / v['n']:.2f} ({v['ci'][0]:.2f}–{v['ci'][1]:.2f})"
        d = P["residual-noise"]
        md.append(f"| {r['label']} ({r['kind']}) | {len(S)} | " + " | ".join(rate(A[x]) for x in ARMS) +
                  f" | {P['noise-pi0']['p']:.2g} | {P['residual-pi0']['p']:.2g} | {d['only_first']} / {d['only_second']}, {d['p']:.2g} |")
    md += ["", "Pooled over the tasks without the bowl, same starts (exact McNemar): " + "; ".join(
        f"{ARMS[x][0]} vs {ARMS[y][0]}: {b} vs {c}, p = {mcnemar(b, c):.2g}" for (x, y), (b, c) in pooled.items()) + ".", "",
        "| task | arm | median steps of the successes | Astra calls per episode | failed starts |", "|---|---|---:|---:|---|"]
    for r in R.values():
        for arm, v in r["arms"].items():
            f = v["failed"]
            md.append(f"| {r['label']} | {ARMS[arm][0]} | {v['median_steps'] or '–'} | {v['calls']:.1f} | {f if len(f) <= 12 else str(len(f)) + ' starts'} |")
    md += ["", "Brackets: Wilson 95 % interval. Seeds 100–149 = the 50 official start states."]
    R["pooled"] = {f"{x}-{y}": dict(only_first=b, only_second=c, p=mcnemar(b, c)) for (x, y), (b, c) in pooled.items()}
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(R, indent=2) + "\n")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
