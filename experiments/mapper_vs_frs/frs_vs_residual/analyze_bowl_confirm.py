"""Pre-registered check on the three bowl tasks (DESIGN_bowl_confirm.md): mapper against the shrunk residual, paired on (task, start state).

    python -m experiments.mapper_vs_frs.frs_vs_residual.analyze_bowl_confirm --run runs/mapper_vs_frs/frs_vs_residual/bowl_confirm \
        --old runs/mapper_vs_frs/frs_vs_residual/stage1 --out runs/mapper_vs_frs/frs_vs_residual/bowl_confirm/summary.json"""

import argparse
import json
import math
from pathlib import Path

TASKS, ARMS = (13, 14, 36), ("base", "map_lam", "blend")


def load(run, seeds):
    r = {}
    for t in TASKS:
        for line in open(Path(run) / f"libero_90_{t}" / "episodes.jsonl"):
            e = json.loads(line)
            if e["arm"] in ARMS and e["seed"] in seeds:
                r[e["arm"], t, e["seed"]] = int(e["success"])
    assert len(r) == len(TASKS) * len(ARMS) * len(seeds), (run, len(r))
    return r


def test(r):
    """Successes per arm, the discordant pairs, and the exact two-sided sign test of mapper against residual."""
    keys = sorted({k[1:] for k in r})
    noise = sum(r[("map_lam", *k)] > r[("blend", *k)] for k in keys)
    resid = sum(r[("map_lam", *k)] < r[("blend", *k)] for k in keys)
    n = noise + resid
    p = min(1, 2 * sum(math.comb(n, i) for i in range(min(noise, resid) + 1)) / 2 ** n) if n else 1
    return dict(n=len(keys), **{a: sum(r[(a, *k)] for k in keys) for a in ARMS}, only_noise=noise, only_residual=resid, p=p,
                per_task={t: {a: sum(r[(a, *k)] for k in keys if k[0] == t) for a in ARMS} for t in TASKS})


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True, help="folder with s110/ and s120/")
    p.add_argument("--old", type=Path, required=True, help="the first 10 start states (stage1)")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    new = {**load(a.run / "s110", range(110, 120)), **load(a.run / "s120", range(120, 130))}
    old = load(a.old, range(100, 110))
    out = dict(new=test(new), old=test(old), pooled=test({**old, **new}))
    out["confirmed"] = out["new"]["map_lam"] > out["new"]["blend"] and out["new"]["p"] < .05
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
