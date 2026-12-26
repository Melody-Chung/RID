"""vlm_planner, n = 50 (see DESIGN_50_starts.md): success of pi0 alone / Astra + noise / Astra + residual on all start states of task 46.

    python -m experiments.planner_steering.vlm_planner.analyze_n50 --out runs/planner_steering/vlm_planner/n50_report"""
import argparse
import json
from math import comb, sqrt
from pathlib import Path

# arm -> label, folders with the first five start states (`run.sh v3`; the older name is the one of our own raw data)
ARMS = dict(pi0=("pi0 alone", ("v3_pi0", "v2_baseline")), noise=("Astra + noise", ("v3_noise",)), residual=("Astra + residual", ("v3_residual", "v3_direct")))
T = "libero_90_46"


def episodes(f):
    return {e["seed"]: e for e in map(json.loads, open(f))} if f.exists() else {}


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def load(root):
    E = {}
    for arm, (_, old) in ARMS.items():
        E[arm] = next((e for e in (episodes(root / o / T / "episodes.jsonl") for o in old) if e), {})
        for d in sorted((root / "n50").glob(f"{arm}_s???")):
            E[arm].update(episodes(d / T / "episodes.jsonl"))
    return E


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="runs/planner_steering/vlm_planner")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    if (out / "summary.json").exists():
        raise SystemExit(f"{out}/summary.json exists; use a new --out")
    E = load(Path(a.root))
    common = sorted(set.intersection(*(set(v) for v in E.values())))
    R, md = {}, ["# vlm_planner, n = 50: Astra live on task 46 (soup -> basket)", ""]
    for name, S in (("all starts", common), ("new starts only (105-149)", [s for s in common if s >= 105])):
        if not S:
            continue
        R[name] = dict(n=len(S), arms={}, paired={})
        md += [f"## {name}: n = {len(S)} per arm", "", "| arm | success | rate (95 % CI) | median steps of the successes | Astra calls per episode |", "|---|---:|---|---:|---:|"]
        for arm, (lab, _) in ARMS.items():
            ok = [s for s in S if E[arm][s]["success"]]
            lo, hi = wilson(len(ok), len(S))
            st = sorted(E[arm][s]["steps"] for s in ok)
            calls = sum(E[arm][s]["llm_calls"] for s in S) / len(S) if arm != "pi0" else 0
            R[name]["arms"][arm] = dict(k=len(ok), n=len(S), ci=[lo, hi], median_steps=st[len(st) // 2] if st else None, calls=calls)
            md.append(f"| {lab} | {len(ok)}/{len(S)} | {len(ok) / len(S):.2f} ({lo:.2f}–{hi:.2f}) | {st[len(st) // 2] if st else '–'} | {calls:.1f} |")
        md += ["", "| comparison | only the first | only the second | exact McNemar p |", "|---|---:|---:|---:|"]
        for x, y in (("noise", "pi0"), ("residual", "pi0"), ("residual", "noise")):
            b = sum(E[x][s]["success"] and not E[y][s]["success"] for s in S)
            c = sum(E[y][s]["success"] and not E[x][s]["success"] for s in S)
            R[name]["paired"][f"{x}-{y}"] = dict(only_first=b, only_second=c, p=mcnemar(b, c))
            md.append(f"| {ARMS[x][0]} vs {ARMS[y][0]} | {b} | {c} | {mcnemar(b, c):.3g} |")
        md += ["", "Failed starts: " + "; ".join(f"{ARMS[x][0]}: {[s for s in S if not E[x][s]['success']]}" for x in ("noise", "residual")), ""]
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(R, indent=2) + "\n")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
