"""avoiding S3: gates per training step and the step part B runs on (ROADMAP section 3). Writes runs/multimodal_policies/avoiding/chosen.json."""

import json
from pathlib import Path
import sys

import numpy as np

STEPS = (("_k2", 2000), ("_k5", 5000), ("_k10", 10000), ("_k20", 20000), ("", 40000))
G1, G2 = 0.80, 0.25


def table(root):
    A = {f.stem: json.load(open(f)) for f in sorted(Path(root, "part_a").glob("*.json"))}
    rows = []
    for suf, n in STEPS:
        c = [A[k] for k in (f"flow_s{i}{suf}" for i in range(9)) if k in A]
        if not c:
            continue
        m = lambda f: float(np.mean([f(r) for r in c]))
        sw = lambda L, t: float(np.mean([r["switch"][f"{L}|{t}"]["other_gap"] or 0.0 for r in c]))
        rows.append(dict(suffix=suf, steps=n, policies=len(c), success=m(lambda r: r["alone"]["success"]), collided=m(lambda r: r["alone"]["collided"]),
                         routes=m(lambda r: r["alone"]["routes"]), entropy=m(lambda r: r["alone"]["entropy"]),
                         switch_early=[sw(L, "early") for L in range(3)], switch_late=[sw(L, "late") for L in range(3)],
                         sd_cm=[m(lambda r, k=f"{L}|early": r["open"][k]["sd_cm"]) for L in range(3)],
                         share=[m(lambda r, k=f"{L}|early": r["open"][k]["share"]) for L in range(3)],
                         per_seed_success=[r["alone"]["success"] for r in c]))
    return rows


def choose(rows):
    for rule, f in (("all rows", lambda r: np.mean(r["switch_early"])), ("row 1 only", lambda r: r["switch_early"][0])):
        ok = [r for r in rows if r["success"] >= G1 and f(r) >= G2]
        if ok:
            return dict(suffix=ok[-1]["suffix"], steps=ok[-1]["steps"], rule=rule)
    return dict(suffix=None, steps=None, rule="no step passes G1 and G2")


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "runs/multimodal_policies/avoiding"
    rows = table(root)
    c = choose(rows)
    for r in rows:
        print(f"{r['steps']:6d} steps, {r['policies']} policies: success {r['success']:.2f} routes {r['routes']:.1f} entropy {r['entropy']:.2f} "
              f"other gap with fresh noise early {np.round(r['switch_early'], 2)} late {np.round(r['switch_late'], 2)}")
    print("chosen:", c)
    Path(root, "chosen.json").write_text(json.dumps(dict(chosen=c, table=rows), indent=1))


if __name__ == "__main__":
    main()
