"""avoiding part A for one policy: does it work (G1), and does it keep a second way at a state (G2)?

    python -m experiments.multimodal_policies.avoiding.part_a --model runs/multimodal_policies/avoiding/models/flow_s0.pt --out runs/multimodal_policies/avoiding/part_a
"""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.multimodal_policies.avoiding.common import CELLS, command, fit_direction, replan_states
from experiments.multimodal_policies.avoiding.policy import Policy, noise
from experiments.multimodal_policies.avoiding.rollout import EXEC, run
from experiments.multimodal_policies.avoiding.sim import START, Pool


def entropy24(codes):
    """D3IL's route entropy: log base 24 over the routes of the successful episodes."""
    if not len(codes):
        return 0.0
    p = np.unique(codes, return_counts=True)[1] / len(codes)
    return float(-(p * np.log(p)).sum() / np.log(24))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", default="runs/multimodal_policies/avoiding/part_a")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--states", type=int, default=20)
    p.add_argument("--fresh", type=int, default=4)
    p.add_argument("--workers", type=int, default=22)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pol, pool = Policy(a.model), Pool(a.workers)
    res = dict(name=pol.name)
    z = noise([1], 0)[:, 0]
    res["det"] = float(np.abs(pol(START[None], START[None], z) - pol(START[None], START[None], z)).max())
    R = run(pool, pol, [dict(stream=1000 + i) for i in range(a.episodes)])
    ok = [r for r in R if r["success"]]
    code = [r["gaps"][0] * 12 + r["gaps"][1] * 4 + r["gaps"][2] for r in ok]
    res["alone"] = dict(n=len(R), success=float(np.mean([r["success"] for r in R])), collided=float(np.mean([r["collided"] for r in R])),
                        timeout=float(np.mean([r["timeout"] for r in R])), routes=len(set(code)), entropy=entropy24(code),
                        gap_share=[np.bincount([r["gaps"][L] for r in R if r["gaps"][L] >= 0], minlength=L + 2).tolist() for L in range(3)],
                        steps=float(np.median([r["steps"] for r in ok])) if ok else None)
    # second way at a state: continue the first episodes with fresh noise from each decision point
    base = {r["stream"]: r for r in ok[: a.states]}
    eps, key = [], []
    for L, timing in CELLS:
        for s, b in base.items():
            c = command(s, b, L)
            for f in range(a.fresh):
                eps.append(dict(stream=s, L=L, timing=timing, S=c["S"], xt=c["xt"], arm="alone", alt=700000 + 10 * s + f))
                key.append((L, timing, s))
    F = run(pool, pol, eps)
    pool.close()
    res["switch"], states = {}, {}
    for L, timing in CELLS:
        rs = [(r, base[s]) for r, (l, t, s) in zip(F, key) if (l, t) == (L, timing) and r["trig"] is not None]
        reach = [(r, b) for r, b in rs if r["gaps"][L] >= 0]
        res["switch"][f"{L}|{timing}"] = dict(n=len(rs), other_gap=float(np.mean([r["gaps"][L] != b["gaps"][L] for r, b in reach])) if reach else None,
                                              success=float(np.mean([r["success"] for r, _ in rs])) if rs else None,
                                              dist_cm=float(100 * np.median([r["trig"]["dist"] for r, _ in rs])) if rs else None)
        seen = {}
        for r, (l, t, s) in zip(F, key):
            if (l, t) == (L, timing) and r["trig"] is not None:
                seen[s] = (r["trig"]["des"], r["trig"]["cur"])
        states[(L, timing)] = list(seen.values())
    # open loop at the decision points: spread of the 5-step x displacement over noises, and its share of the variance
    Z = noise(np.arange(256) + 5000, 0)[:, 0]
    res["open"] = {}
    for (L, timing), st in states.items():
        D = np.array([100 * pol(np.repeat(d[None], 256, 0), np.repeat(c[None], 256, 0), Z)[:, :EXEC, 0].sum(1) for d, c in st])
        if len(D) > 1:
            w = D.var(1, ddof=1).mean()
            res["open"][f"{L}|{timing}"] = dict(sd_cm=float(np.median(D.std(1, ddof=1))), share=float(w / (w + D.mean(1).var(ddof=1))),
                                                both_signs=float(np.mean(np.minimum((D > 1).mean(1), (D < -1).mean(1)) >= 0.25)))
    res["direction_agreement"] = fit_direction(pol, replan_states(ok[:12], 2))[1] if ok else None
    np.savez_compressed(out / f"{pol.name}.npz", paths=np.array([np.pad(r["path"], ((0, 251 - len(r["path"])), (0, 0)), constant_values=np.nan) for r in R]),
                        success=np.array([r["success"] for r in R]))
    (out / f"{pol.name}.json").write_text(json.dumps(res))
    sw = [v["other_gap"] for k, v in res["switch"].items() if k.endswith("early") and v["other_gap"] is not None]
    print(f"[avoiding] {pol.name}: det {res['det']:.2g} success {res['alone']['success']:.2f} collided {res['alone']['collided']:.2f} routes "
          f"{res['alone']['routes']} entropy {res['alone']['entropy']:.2f}; other gap with fresh noise, early {np.round(sw, 2)} late "
          f"{[None if v['other_gap'] is None else round(v['other_gap'], 2) for k, v in res['switch'].items() if k.endswith('late')]}; "
          f"x spread cm {[round(v['sd_cm'], 2) for v in res['open'].values()]}", flush=True)


if __name__ == "__main__":
    main()
