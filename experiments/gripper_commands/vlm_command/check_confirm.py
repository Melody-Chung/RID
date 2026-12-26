"""vlm_command-confirm, post hoc checks (CPU, not in the rule): the tests recomputed from the raw rows, where the difference comes from, how fragile p is, and
grasps that were made but not kept.

    python -m experiments.gripper_commands.vlm_command.check_confirm --run runs/gripper_commands/vlm_command/once_weak_confirm/full --out runs/gripper_commands/vlm_command/once_weak_confirm/report"""

import argparse
import json
from math import comb
from pathlib import Path

N, R, M, S24 = "once_pos_noise", "once_pos_resid", "once_pos_resid_must", "resid_24"
NAMES = {"pi0": "π0 alone", N: "weak VLM, noise", R: "weak VLM, residual", M: "weak VLM, residual, must choose", S24: "no VLM, residual from step 24"}


def mcnemar(a, b):
    n = a + b
    return 1. if n == 0 else min(1, 2 * sum(comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    X = {}
    for f in sorted(Path(args.run).glob("b*/*/rows.jsonl")):
        for line in open(f):
            r = json.loads(line)
            k, d = (r["task"], r["seed"], r["h"]), X.setdefault(r["arm"], {})
            assert k not in d, f"duplicate {r['arm']} {k}"
            d[k] = r
    ks = sorted(X["pi0"])
    assert all(sorted(X[a]) == ks for a in NAMES)

    def count(a, b, f, sel=ks):
        x = [(bool(f(X[a][k])), bool(f(X[b][k]))) for k in sel]
        return sum(i and not j for i, j in x), sum(j and not i for i, j in x)

    ok, up = (lambda r: r["success"]), (lambda r: r["lifted_max"] >= 3)
    md = ["# vlm_command-confirm: post hoc checks", "", "Computed from the raw rows, separately from `analyze_confirm.py`. Not part of the rule; p not corrected.", "",
          "## Successes by object and height (24 starts per cell)", "", "| arm | soup 10 cm | soup 15 cm | ketchup 10 cm | ketchup 15 cm |", "|---|---:|---:|---:|---:|"]
    for a, nm in NAMES.items():
        md.append(f"| {nm} | " + " | ".join(str(sum(X[a][k]["success"] for k in ks if k[0] == t and k[2] == h)) for t in (46, 58) for h in (10, 15)) + " |")
    same = all(len({X[a][k]["success"] for a in NAMES}) == 1 for k in ks if k[0] == 46)
    md += ["", f"Soup: all five arms have the same outcome at every start: {same}.", "", "## Noise against each arm", "",
           "| noise − | by the rule: only noise / only other | p | per scene (both heights summed): more with noise / with other | p | lifted ≥ 3 cm at any time: noise vs other | only noise / only other | p |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for b in (R, M, S24, "pi0"):
        a1, b1 = count(N, b, ok)
        scene = {}
        for k in ks:
            scene[k[:2]] = scene.get(k[:2], 0) + int(X[N][k]["success"]) - int(X[b][k]["success"])
        a2, b2 = sum(v > 0 for v in scene.values()), sum(v < 0 for v in scene.values())
        a3, b3 = count(N, b, up)
        md.append(f"| {NAMES[b]} | {a1} / {b1} | {mcnemar(a1, b1):.3f} | {a2} / {b2} | {mcnemar(a2, b2):.3f} | {sum(up(X[N][k]) for k in ks)} vs {sum(up(X[b][k]) for k in ks)} | {a3} / {b3} | {mcnemar(a3, b3):.4f} |")
    a1, b1 = count(N, R, ok)
    md += ["", f"Primary test if one episode had gone the other way: {a1 - 1} / {b1}: p = {mcnemar(a1 - 1, b1):.3f}; {a1} / {b1 + 1}: p = {mcnemar(a1, b1 + 1):.3f}.", "",
           "## Lifted ≥ 3 cm at some time, but not a success at step 64", "", "| arm | episodes | object back below 3 cm by step 56 | gripper commanded open at step 56 |", "|---|---:|---:|---:|"]
    for a, nm in NAMES.items():
        L = [r for r in X[a].values() if up(r) and not r["success"]]
        c = [(r["chunks"][0]["obj"][2], r["chunks"][-1]) for r in L]
        md.append(f"| {nm} | {len(L)} | {sum(e['obj'][2] - z < 3 for z, e in c)} | {sum(e['grip_action'] < 0 for _, e in c)} |")
    (Path(args.out) / "check.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
