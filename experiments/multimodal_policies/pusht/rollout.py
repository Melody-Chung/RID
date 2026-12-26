"""pusht closed loop: batched episodes with a per-chunk command arm. Noise for (episode, chunk) is fixed by the episode's
stream, so every arm sees the same noise.

Arms (S = commanded side per episode, +1 / -1):
  alone   no command
  noise   the noise component along the direction that moves the pusher along the tangent toward S is set to c; the direction
          is B @ tangent (normalised), B (32, 2) = one shared map from noise to the pusher's x / y motion, fitted on other states
  random  the same along a random unit direction (one per episode)
  resid   the 8 executed targets are moved by `px` along the tangent that turns the pusher around the block toward S
  best8   8 noises (the first is the episode's own): keep the first whose predicted chunk turns >= TURN8 toward S, else the
          one that turns most toward S
until = "first": the command acts on the first chunk only; "contact": on every chunk until the first contact.
"""

import numpy as np

from experiments.multimodal_policies.pusht.data import obs_of
from experiments.multimodal_policies.pusht.sim import cog, side_of

EXEC, TURN8 = 8, 10.0


def noise(streams, chunk, k=1):
    """(N, k, 16, 2); stream = any non-negative int."""
    return np.stack([np.random.default_rng([int(s), chunk]).standard_normal((k, 16, 2)) for s in streams]).astype(np.float32)


def chunk_turn(cur, acts):
    """Signed angle (deg) swept around the block by the executed targets: cur (N, 5), acts (N, >= 8, 2) -> (N,)."""
    c = cog(cur)[:, None]
    p = np.concatenate([cur[:, None, :2], acts[:, :EXEC]], 1) - c
    th = np.unwrap(np.arctan2(p[..., 1], p[..., 0]), axis=1)
    return np.degrees(th[:, -1] - th[:, 0])


def set_component(z, w, v):
    """z (N, 16, 2), w (N, 32) unit, v (N,) -> z with component v along w."""
    f = z.reshape(len(z), 32)
    return (f + (v - (f * w).sum(1))[:, None] * w).reshape(z.shape).astype(np.float32)


def tangent(cur, S):
    r = cur[:, :2] - cog(cur)
    r = r / np.linalg.norm(r, axis=1, keepdims=True)
    return S[:, None] * np.stack([-r[:, 1], r[:, 0]], -1)           # d(angle) > 0 direction, times S


def push_direction(B, cur, S):
    W = tangent(cur, S) @ B.T
    return W / np.linalg.norm(W, axis=1, keepdims=True)


def run(pool, policy, starts, streams, arm="alone", S=None, until="contact", w=None, c=0.0, px=0.0, steps=300):
    """arm, until, c and px may be one value or one per episode, so many settings run as one batch (see run_many)."""
    N = len(starts)
    full = lambda v, t: np.array(np.broadcast_to(np.asarray(v), (N,)), t)
    arm, until, c, px = full(arm, object), full(until, object), full(c, float), full(px, float)
    cur = pool.reset(starts)
    start, prev = cur.copy(), cur.copy()
    act = arm != "alone"
    W = np.zeros((N, 32))
    for i in np.flatnonzero(arm == "random"):
        r = np.random.default_rng([int(streams[i]), 999]).standard_normal(32)
        W[i] = r / np.linalg.norm(r)
    ST, CV, CT, AC = [cur[:, None]], [], [], []
    for k in range(steps // EXEC + (steps % EXEC > 0)):
        z = noise(streams, k)[:, 0]
        o = obs_of(prev, cur)
        i = np.flatnonzero(act & np.isin(arm, ("noise", "random")))
        if len(i):
            q = i[arm[i] == "noise"]
            if len(q):
                W[q] = push_direction(w, cur[q], S[q])
            z[i] = set_component(z[i], W[i], c[i])
        a = policy(o, z)
        i = np.flatnonzero(act & (arm == "best8"))
        if len(i):
            Z = noise(streams[i], k, 8)
            X = policy(np.repeat(o[i], 8, 0), Z.reshape(-1, 16, 2)).reshape(len(i), 8, 16, 2)
            t = np.stack([chunk_turn(cur[i], X[:, j]) for j in range(8)], 1) * S[i, None]
            j = np.where((t >= TURN8).any(1), (t >= TURN8).argmax(1), t.argmax(1))
            a[i], z[i] = X[np.arange(len(i)), j], Z[np.arange(len(i)), j]
        i = np.flatnonzero(act & (arm == "resid"))
        if len(i):
            a[i] += px[i, None, None] * tangent(cur[i], S[i])[:, None]
        a = np.clip(a, 0, 512)
        if k == 0:
            A0, TY = a[:, :EXEC].copy(), (z ** 2).mean((1, 2))
        n = min(EXEC, steps - k * EXEC)
        s, cv, ct = pool.step(a[:, :n])
        ST.append(s); CV.append(cv); CT.append(ct); AC.append(a[:, :n])
        prev, cur = (s[:, -2] if n > 1 else cur), s[:, -1]
        act = act & ~ct.any(1) & (until != "first")
    ST, CV, CT, AC = (np.concatenate(v, 1) for v in (ST, CV, CT, AC))
    lab = [side_of(ST[i], CT[i]) for i in range(N)]
    return dict(turn=np.array([x[0] for x in lab]), side=np.array([x[1] for x in lab]),
                contact=np.array([-1 if x[2] is None else x[2] for x in lab]), best=CV.max(1),
                first=A0, typ=TY, start=start, states=ST, jerk=np.abs(np.diff(AC[:, :40], 2, axis=1)).mean((1, 2)))


def run_many(pool, policy, starts, specs, w=None, steps=300):
    """specs: {name: dict(streams, arm, S, until, c, px)} over the same starts -> {name: result}, in one batch."""
    n, d = len(starts), dict(arm="alone", S=np.zeros(len(starts)), until="contact", c=0.0, px=0.0)
    cat = lambda k: np.concatenate([np.broadcast_to(np.asarray(q.get(k, d.get(k)), object), (n,)) for q in specs.values()])
    r = run(pool, policy, np.tile(starts, (len(specs), 1)), cat("streams").astype(np.int64), cat("arm"), cat("S").astype(float),
            cat("until"), w, cat("c").astype(float), cat("px").astype(float), steps)
    return {k: {f: v[i * n:(i + 1) * n] for f, v in r.items()} for i, k in enumerate(specs)}
