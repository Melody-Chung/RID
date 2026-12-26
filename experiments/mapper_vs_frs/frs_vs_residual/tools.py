"""frs_vs_residual CPU helpers.

    python -m experiments.mapper_vs_frs.frs_vs_residual.tools select --run runs/mapper_vs_frs/frs_vs_residual/stage0 --out runs/mapper_vs_frs/frs_vs_residual/stage0/tasks.json
    python -m experiments.mapper_vs_frs.frs_vs_residual.tools lam --run runs/mapper_vs_frs/frs_vs_residual/calib --out runs/mapper_vs_frs/frs_vs_residual/calib/calib.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

MAX_BASE = 0.5
N_TASKS = 12
ALWAYS = (46, 58)
HARM = (0.5, 0.8)        # second tier: tasks the policy mostly solves alone (can steering break them?)


def load(run):
    rows = []
    for f in sorted(Path(run).glob("*/episodes.jsonl")):
        rows += [json.loads(l) for l in open(f)]
    return rows


def select(run, out):
    rows = load(run)
    tasks = sorted({r["task"] for r in rows})
    table = {}
    for t in tasks:
        rs = [r for r in rows if r["task"] == t and r["arm"] == "base"]
        lang = json.loads((Path(run) / f"libero_90_{t}" / "sanity.json").read_text()).get("language", "")
        table[t] = dict(n=len(rs), rate=float(np.mean([r["success"] for r in rs])), obj=rs[0]["obj"], cont=rs[0]["cont"],
                        first_hold=float(np.mean([r["first_hold"] is not None for r in rs])), language=lang)
    ok = [t for t in tasks if table[t]["n"] >= 10 and table[t]["rate"] <= MAX_BASE and table[t]["cont"]]
    chosen = [t for t in ALWAYS if t in ok]
    rest = [t for t in ok if t not in chosen]
    rng = np.random.default_rng(22)
    rng.shuffle(rest)
    chosen += sorted(rest[:max(0, N_TASKS - len(chosen))])
    harm = [t for t in tasks if table[t]["n"] >= 10 and HARM[0] < table[t]["rate"] <= HARM[1] and table[t]["cont"]]
    chosen += harm
    res = dict(rule=f"base <= {MAX_BASE}, up to {N_TASKS}, always {ALWAYS} if they qualify, rest random (seed 22); "
                    f"plus harm tier {HARM[0]} < base <= {HARM[1]}",
               chosen=sorted(chosen), harm_tier=harm, table={str(k): v for k, v in table.items()})
    Path(out).write_text(json.dumps(res, indent=1))
    for t in tasks:
        v = table[t]
        print(f"{t:3d} {v['rate']:.2f} hold {v['first_hold']:.2f} {'*' if t in chosen else ' '} {v['obj']} -> {v['cont']}"
              f"  '{v['language']}'")
    print("chosen:", ",".join(map(str, sorted(chosen))))


def lam(run, out):
    rows = load(run)
    sh, typs, dg, dr = [], [], [], []
    per_task = {}
    for r in rows:
        for c in r["chunks"]:
            if c.get("shrink_frs") is None:
                continue
            sh.append(c["shrink_frs"])
            typs.append(c["typ_frs"])
            dg.append(c["frs_dgrip"])
            dr.append(c["frs_drot"])
            per_task.setdefault(r["task"], []).append(c["shrink_frs"])
    sh = np.asarray(sh)
    res = dict(lam=float(np.median(sh)), n_chunks=int(len(sh)), q25=float(np.quantile(sh, 0.25)),
               q75=float(np.quantile(sh, 0.75)), typ_frs_median=float(np.median(typs)),
               frs_dgrip_mean=float(np.mean(dg)), frs_drot_mean=float(np.mean(dr)),
               per_task={str(k): float(np.median(v)) for k, v in per_task.items()})
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("select", "lam"))
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    {"select": select, "lam": lam}[a.cmd](a.run, a.out)
