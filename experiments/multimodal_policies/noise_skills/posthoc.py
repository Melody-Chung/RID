"""noise_skills, after the fact: do the steering arms work where the policy itself still offers the commanded gap?

Cell = (training, row, own gap, direction). Openness of a cell = how often ordinary noise takes the commanded gap there, taken from half of the
test streams; the arms are scored on the other half (and the halves swapped), so no episode sorts and scores itself.
python -m experiments.multimodal_policies.noise_skills.posthoc [output folder]
"""
import json
import sys
from pathlib import Path

import numpy as np


def main():
    out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/multimodal_policies/noise_skills/skills/posthoc")
    out_dir.mkdir(parents=True, exist_ok=True)
    ARMS = ("fresh", "skill", "push", "res_hold", "res_once", "ctrl")
    D = [json.load(open(f)) for f in sorted(Path("runs/multimodal_policies/noise_skills/skills/data").glob("*.json"))]
    out, md = {}, ["| ordinary noise takes the commanded gap in this cell (other half of the streams) | episodes | " + " | ".join(ARMS) + " |", "|---|---:|" + "---:|" * len(ARMS)]
    E = []
    for i, d in enumerate(D):
        A = d["arms"]
        key = lambda m: (m["L"], m["own"], m["S"])
        for h in (0, 1):
            op = {}
            for m, f in zip(A["alone"], A["fresh"]):
                assert (m["stream"], m["L"]) == (f["stream"], f["L"])
                if m["stream"] % 2 == h:
                    op.setdefault(key(m), []).append(f["moved"])
            for j, m in enumerate(A["alone"]):
                if m["stream"] % 2 != h and len(op.get(key(m), [])) >= 3:
                    E.append(dict(seed=i, L=m["L"], stream=m["stream"], open=np.mean(op[key(m)]), n=len(op[key(m)]), **{a: A[a][j]["good"] for a in ARMS}, **{a + "_c": A[a][j]["collided"] for a in ARMS}))
    for lab, lo, hi in (("below 0.10", -1, .1), ("0.10 to 0.30", .1, .3), ("0.30 and more", .3, 2)):
        s = [e for e in E if lo <= e["open"] < hi]
        out[lab] = dict(n=len(s), rows=[sum(e["L"] == L for e in s) for L in range(3)], good={a: float(np.mean([e[a] for e in s])) for a in ARMS}, collided={a: float(np.mean([e[a + "_c"] for e in s])) for a in ARMS})
        md.append(f"| {lab} | {len(s)} (rows 1 / 2 / 3: {' / '.join(map(str, out[lab]['rows']))}) | " + " | ".join(f"{out[lab]['good'][a]:.2f} ({out[lab]['collided'][a]:.2f})" for a in ARMS) + " |")
    fail = {a: {} for a in ARMS}
    for a in ARMS:
        M = [m for d in D for m in d["arms"][a]]
        fail[a] = dict(good=np.mean([m["good"] for m in M]), collided=np.mean([m["collided"] for m in M]), own_gap_safe=np.mean([m["success"] and m["gap"] == m["own"] for m in M]),
                       other=np.mean([not m["good"] and not m["collided"] and not (m["success"] and m["gap"] == m["own"]) for m in M]))
    md += ["", "Success (collisions). ", "", "| arm | commanded gap and goal | collided | safe, but took its own gap | other |", "|---|---:|---:|---:|---:|"] + [f"| {a} | " + " | ".join(f"{v:.2f}" for v in f.values()) + " |" for a, f in fail.items()]
    (out_dir / "posthoc.md").write_text("\n".join(md) + "\n")
    json.dump(dict(open=out, ends={a: {k: float(v) for k, v in f.items()} for a, f in fail.items()}), open(out_dir / "posthoc.json", "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
