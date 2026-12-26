"""pusht part B for one policy: command "go around on the side you would NOT have taken", noise against residual.

Tuning (direction w, strengths, first chunk / until contact) uses the 40 calibration states only; the test uses the 40
symmetric states with 100 paired (state, stream) episodes.

    python -m experiments.multimodal_policies.pusht.part_b --model runs/multimodal_policies/pusht/models/flow_both_s0.pt --out runs/multimodal_policies/pusht/part_b
"""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.multimodal_policies.pusht.data import obs_of
from experiments.multimodal_policies.pusht.policy import Policy
from experiments.multimodal_policies.pusht.rollout import noise, push_direction, run, run_many, set_component
from experiments.multimodal_policies.pusht.sim import Pool

CS, PX, UNTIL = (0.5, 1.0, 1.5, 2.0), (10, 20, 40, 60, 80, 120, 160, 200, 250, 300), ("first", "contact")
OK = 0.80


def fit_direction(pol, states, K=512):
    """Shared map B (32, 2): mean over states of cov(noise, 8th target's x / y), each state scaled by its own spread.
    Returns B and how well one state's map agrees with the others (median cosine between states)."""
    Z = noise(np.arange(K) + 9000, 0)[:, 0]
    F, Bs = Z.reshape(K, -1), []
    for s in states:
        d = pol(np.repeat(obs_of(s, s)[None], K, 0), Z)[:, 7]
        d = (d - d.mean(0)) / np.sqrt(d.var(0).sum())
        Bs.append((F - F.mean(0)).T @ d / K)
    V = np.array(Bs).reshape(len(Bs), -1)
    V = V / np.linalg.norm(V, axis=1, keepdims=True)
    return np.mean(Bs, 0), float(np.median((V @ V.T)[np.triu_indices(len(V), 1)]))


def natural(pol, states, K=256):
    """Executed first chunks the policy itself produces at each state: (n, K, 16)."""
    Z = noise(np.arange(K) + 20000, 0)[:, 0]
    return np.stack([pol(np.repeat(obs_of(s, s)[None], K, 0), Z)[:, :8].reshape(K, -1) for s in states])


def nn_ratio(chunk, cloud):
    """Distance to the nearest of the policy's own chunks / the median such distance among its own chunks."""
    D = np.linalg.norm(cloud[:, None] - cloud[None], axis=-1)
    np.fill_diagonal(D, np.inf)
    return float(np.linalg.norm(cloud - chunk.reshape(-1), axis=1).min() / np.median(D.min(1)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", default="runs/multimodal_policies/pusht/data")
    p.add_argument("--out", default="runs/multimodal_policies/pusht/part_b")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--cal-episodes", type=int, default=80)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pol, pool = Policy(a.model), Pool()
    S = np.load(Path(a.data) / "states.npz")
    res = dict(name=pol.name)

    def paired(states, n, stream0):
        idx, st = np.arange(n) % len(states), np.arange(n) // len(states) + stream0
        streams = st * 1000 + idx
        base = run(pool, pol, states[idx], streams)
        return states[idx], streams, base, -np.where(base["turn"] >= 0, 1, -1)

    score = lambda r, s: float(((r["side"] == s) & (r["best"] >= OK)).mean())
    # ---- calibration
    cal = S["calib"]
    w, agree = fit_direction(pol, cal)
    x, st, base, s = paired(cal, a.cal_episodes, 50)
    tune = dict(noise={}, resid={})
    spec = {("noise", f"{u}|{c}"): dict(streams=st, arm="noise", S=s, until=u, c=c) for u in UNTIL for c in CS}
    spec |= {("resid", f"{u}|{q}"): dict(streams=st, arm="resid", S=s, until=u, px=q) for u in UNTIL for q in PX}
    for (kind, key), r in run_many(pool, pol, x, spec, w).items():
        tune[kind][key] = score(r, s)
    best = lambda d, u=None: max((k for k in d if u is None or k.startswith(u)), key=lambda k: d[k]).split("|")
    nu, nc = best(tune["noise"])
    ru, rq = best(tune["resid"])
    # matched residual: as many px along the tangent as the noise push moves the predicted pusher target, first chunk
    z = noise(st, 0)[:, 0]
    o = obs_of(x, x)
    shift = (pol(o, set_component(z, push_direction(w, x, s), np.full(len(z), float(nc)))) - pol(o, z))[:, :8].mean(1)
    match = float(np.linalg.norm(shift, axis=1).mean())
    res["tuned"] = dict(direction_agreement=agree, noise=[nu, float(nc)], resid=[ru, float(rq)],
                        matched_px=match, tune=tune, w=w.tolist())
    # ---- test
    x, st, base, s = paired(S["sym"], a.episodes, 0)
    spec = {"alone, new noise": dict(streams=st + 500000)}
    for u in UNTIL:
        q = dict(streams=st, S=s, until=u)
        spec |= {f"noise|{u}": dict(q, arm="noise", c=float(nc)), f"random|{u}": dict(q, arm="random", c=float(nc)),
                 f"resid_matched|{u}": dict(q, arm="resid", px=match),
                 f"resid_best|{u}": dict(q, arm="resid", px=float(best(tune["resid"], u)[1])), f"best8|{u}": dict(q, arm="best8")}
    arms = {"alone": base, **run_many(pool, pol, x, spec, w)}
    pool.close()
    cloud = natural(pol, S["sym"])
    res["arms"] = {k: dict(side_ok=(r["side"] == s).tolist(), best=r["best"].tolist(), typ=float(r["typ"].mean()),
                           jerk=float(np.median(r["jerk"])), turn=r["turn"].tolist(),
                           nn=[nn_ratio(r["first"][i], cloud[i % len(S["sym"])]) for i in range(len(s))]) for k, r in arms.items()}
    res["command"] = s.tolist()
    np.savez_compressed(out / f"{pol.name}.npz", **{k.replace("|", "__").replace(", ", "_").replace(" ", "_"): r["states"][:, :300].astype(np.float32)
                                                    for k, r in arms.items() if k in ("alone", f"noise|{nu}", f"resid_best|{ru}", "best8|contact")})
    (out / f"{pol.name}.json").write_text(json.dumps(res))
    f = lambda k: f"{np.mean(res['arms'][k]['side_ok']):.2f}/{np.mean(np.array(res['arms'][k]['side_ok']) & (np.array(res['arms'][k]['best']) >= OK)):.2f}"
    print(f"[pusht] {pol.name}: tuned noise {nu} c={nc}, residual {ru} {rq}px, matched {match:.0f}px; side / side+coverage: "
          + ", ".join(f"{k} {f(k)}" for k in arms), flush=True)


if __name__ == "__main__":
    main()
