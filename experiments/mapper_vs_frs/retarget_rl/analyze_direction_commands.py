"""retarget_rl: direction commands only, each centre alone and with DSRL (DESIGN_direction_commands.md), CPU:
    python -m experiments.mapper_vs_frs.retarget_rl.analyze_direction_commands [--run runs/mapper_vs_frs/retarget_rl/panel_b] [--out runs/mapper_vs_frs/retarget_rl/panel_b_report]"""

import argparse
import json
from math import comb
from pathlib import Path

import numpy as np

ARMS = [("pplain", "center", "pi0 alone"), ("pplain", "dsrl", "plain DSRL"), ("pfrs", "center", "FRS (paper)"), ("pfrs", "dsrl", "FRS (paper) + DSRL"), ("pmap", "center", "mapper"), ("pmap", "dsrl", "mapper + DSRL")]
TESTS = [("primary", "pmap_dsrl", "pfrs_dsrl"), ("secondary", "pmap_center", "pfrs_center"), ("secondary", "pfrs_dsrl", "pfrs_center"), ("secondary", "pmap_dsrl", "pmap_center"),
         ("secondary", "pfrs_dsrl", "pplain_dsrl"), ("secondary", "pmap_dsrl", "pplain_dsrl")]


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / 2 / n) / d, z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return c - h, c + h


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="runs/mapper_vs_frs/retarget_rl/panel_b")
    p.add_argument("--out", default="runs/mapper_vs_frs/retarget_rl/panel_b_report")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    E = {}
    for t, s, _ in ARMS:
        f = Path(a.run) / t / f"{t}_{s}" / "eval.jsonl"
        if f.exists():
            E[f"{t}_{s}"] = [json.loads(x) for x in open(f)]
    key = lambda e: (e["seed"], e["target"] if "target" in e else e.get("ti", e.get("named")))
    ok = {k: {key(e): bool(e["named_lift"]) for e in v[-1]["episodes"]} for k, v in E.items()}
    name = {f"{t}_{s}": n for t, s, n in ARMS}
    L = ["# retarget_rl, direction commands: paper FRS against the mapper, each alone and with DSRL", "", "pi0-LIBERO, grasp the named object (3 targets x initial states 140-149, n = 30), direction-only commands, "
         "last evaluation, one RL seed per arm.", "", "| arm | picked the named object | 95 % | evaluations over training |", "|---|---:|---|---|"]
    J = dict(arms={}, tests=[])
    for k, v in E.items():
        r = v[-1]
        c = sum(ok[k].values())
        assert len(ok[k]) == r["n"], (k, len(ok[k]), r["n"])
        lo, hi = wilson(c, r["n"])
        hist = ", ".join(f"{x['tag']} {sum(bool(e['named_lift']) for e in x['episodes'])}" for x in v)
        J["arms"][k] = dict(k=c, n=r["n"], tag=r["tag"], noise_size=r["typ"], history=hist)
        L.append(f"| {name[k]} | {c}/{r['n']} = {c / r['n']:.2f} | {lo:.2f}-{hi:.2f} | {hist} |")
    L += ["", "| | comparison (first - second) | difference | first only / second only | exact p |", "|---|---|---:|---:|---:|"]
    for w, x, y in TESTS:
        if x in ok and y in ok:
            assert ok[x].keys() == ok[y].keys()
            b, c = sum(ok[x][q] and not ok[y][q] for q in ok[x]), sum(ok[y][q] and not ok[x][q] for q in ok[x])
            m = b + c
            pv = min(1., 2 * sum(comb(m, i) for i in range(min(b, c) + 1)) / 2 ** m) if m else 1.
            J["tests"].append(dict(kind=w, a=x, b=y, diff=(b - c) / len(ok[x]), only_a=b, only_b=c, p=pv))
            L.append(f"| {w} | {name[x]} - {name[y]} | {(b - c) / len(ok[x]):+.2f} | {b} / {c} | {pv:.3f} |")
    json.dump(J, open(out / "panel_b.json", "w"), indent=1)
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
