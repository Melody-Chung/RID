"""avoiding pieces shared by part A and part B: base episodes, commands, the noise direction, per-episode measures."""

import numpy as np

from experiments.multimodal_policies.avoiding.policy import noise
from experiments.multimodal_policies.avoiding.rollout import EXEC, run
from experiments.multimodal_policies.avoiding.sim import GAP_X, LEVEL_Y

CELLS = [(L, t) for t in ("early", "late") for L in range(3)]


def base_episodes(pool, pol, streams, n):
    """Policy alone, twice (the simulator's reset leaves ~1 mm of history): keep the first n streams that succeed with the
    same route both times. Returns {stream: result}, and the counts."""
    A, B = (run(pool, pol, [dict(stream=int(s)) for s in streams]) for _ in range(2))
    keep = {int(s): a for s, a, b in zip(streams, A, B) if a["success"] and b["success"] and a["gaps"] == b["gaps"]}
    T = min(len(a["path"]) for a in A + B)
    stat = dict(run=len(A), success=float(np.mean([a["success"] for a in A])), same_route=float(np.mean([a["gaps"] == b["gaps"] for a, b in zip(A, B)])),
                kept=len(keep), repeat_diff_mm_median=float(1000 * np.median([np.abs(a["path"][:T] - b["path"][:T]).max() for a, b in zip(A, B)])))
    return dict(list(keep.items())[:n]), stat, A


def command(stream, base, L):
    """The neighbouring gap of the base episode's gap at row L: dict(L, S, gap, xt)."""
    g, n = base["gaps"][L], len(GAP_X[L])
    S = (1 if (stream + L) % 2 == 0 else -1) if 0 < g < n - 1 else (1 if g == 0 else -1)
    return dict(stream=stream, L=L, S=S, gap=g + S, xt=GAP_X[L][g + S])


def obeyed(r, cmd):
    return bool(r["gaps"][cmd["L"]] == cmd["gap"])


def fit_direction(pol, states, K=256):
    """Unit direction in noise space that moves the 5-step x displacement, shared by all states: mean over states of
    cov(noise, displacement) / sd(displacement). Also the median cosine between the single-state directions."""
    Z = noise(np.arange(K) + 9000, 0)[:, 0]
    F = Z.reshape(K, -1) - Z.reshape(K, -1).mean(0)
    B = []
    for des, cur in states:
        d = pol(np.repeat(des[None], K, 0), np.repeat(cur[None], K, 0), Z)[:, :EXEC, 0].sum(1)
        B.append(F.T @ (d - d.mean()) / K / (d.std() + 1e-12))
    V = np.array(B) / np.linalg.norm(B, axis=1, keepdims=True)
    w = np.mean(B, 0)
    return w / np.linalg.norm(w), float(np.median((V @ V.T)[np.triu_indices(len(V), 1)])) if len(V) > 1 else 1.0


def replan_states(results, every=1):
    return [(r["des"][t].astype(float), r["path"][t].astype(float)) for r in results for t in range(0, len(r["path"]) - 1, EXEC * every)]


def measures(r, cmd):
    """Per-episode numbers after the command: peak hand speed and peak tracking lag in the 10 steps after it starts (cm)."""
    out = dict(obey=obeyed(r, cmd), success=r["success"], collided=r["collided"], timeout=r["timeout"], gap=r["gaps"][cmd["L"]],
               ncmd=r["ncmd"], typ=r["first"]["typ"] if r["first"] else None, dist=r["trig"]["dist"] if r["trig"] else None)
    if r["trig"]:
        t = r["trig"]["t"]
        P, D = r["path"][t:t + 12].astype(float), r["des"][t:t + 12].astype(float)
        out.update(speed=float(100 * np.linalg.norm(np.diff(P, axis=0), axis=1).max()) if len(P) > 1 else 0.0,
                   lag=float(100 * np.linalg.norm(D - P, axis=1).max()))
    return out


def row_reached(r, L):
    return bool((r["path"][:, 1] >= LEVEL_Y[L]).any())
