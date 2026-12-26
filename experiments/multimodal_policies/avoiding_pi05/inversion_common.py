"""avoiding_pi05 (inversion): what both collectors do at every state, and the edits / swap lists. Units: normalised action dims of the policy ("internal")."""

import numpy as np

K, N_OWN, N_SWAP, EDIT = 128, 8, 8, 0.25
EDITS = [("+x", 0, 1), ("-x", 0, -1), ("+y", 1, 1), ("-y", 1, -1)]


def load_states(path, limit=0):
    d = np.load(path)
    S = {k: d[k] for k in ("demo", "row", "t", "des", "cur", "act", "right", "dx", "gap", "image")}
    if limit:                                                    # smoke: the first demos, all three rows
        keep = S["demo"] < limit
        S = {k: v[keep] for k, v in S.items()}
    return S


def shared_noise(H, D):
    return np.random.default_rng(3200).standard_normal((K, H, D)).astype(np.float32)


def swap_demos(S):
    """The demos whose start noises are decoded elsewhere: the first 8 that go left and the first 8 that go right at row 1."""
    i = np.flatnonzero(S["row"] == 0)
    return [i[S["right"][i] == s][:N_SWAP] for s in (False, True)]


def wrong_index(S):
    """For every state the same demo's chunk at another row (a real chunk at the wrong place)."""
    key = {(d, r): i for i, (d, r) in enumerate(zip(S["demo"], S["row"]))}
    return np.array([key[(d, (r + 1) % 3)] for d, r in zip(S["demo"], S["row"])])


def rel_err(rec, want, base=None):
    """|decoded - asked| / |asked| (or / |asked - base| for an edit), per chunk."""
    f = lambda x: np.linalg.norm(x.reshape(len(x), -1), axis=1)
    return f(rec - want) / (f(want if base is None else want - base) + 1e-9)
