"""Shared NumPy helpers for the noise-space analyses (direction_templates, direction_templates (composites), chunk_horizon).

dz = z_direction - z_none, matched by state and inversion method: subtracting
the alpha=0 inversion of the same state removes both z_base and the
inversion's own offset, leaving the change caused by the direction edit.
"""

import json

import numpy as np

from rid.directions import NONE


def load_probe(path):
    with np.load(path, allow_pickle=False) as d:
        groups = {p: {k[2:]: d[k] for k in d.files if k.startswith(p + "_")} for p in "scr"}
        meta = json.loads(str(d["meta_json"]))
    return groups["s"], groups["c"], groups["r"], meta


def inversion_editors(meta):
    return [e for e in meta["editors"] if e.startswith("inv:")]


def noise_deltas(c, editor):
    """{(state, direction, alpha): dz} for one inversion editor, dz = z_dir - z_none."""
    rows = np.flatnonzero(c["editor"] == editor)
    none = {int(c["state_idx"][i]): c["z"][i] for i in rows if c["direction"][i] == NONE}
    out = {}
    for i in rows:
        d = str(c["direction"][i])
        si = int(c["state_idx"][i])
        if d != NONE and si in none:
            out[(si, d, float(c["alpha"][i]))] = (c["z"][i] - none[si]).astype(np.float64)
    return out


def view(dz, dims="act", env_dim=7, k=None):
    """Flatten one noise delta: dims 'act' keeps env dims, 'all' all 32; k keeps the first k steps."""
    x = dz if k is None else dz[:k]
    return (x[:, :env_dim] if dims == "act" else x).ravel()


def pca(X, n=2):
    """(scores, components, explained variance ratio) via SVD on centred rows."""
    X = np.asarray(X, np.float64)
    mean = X.mean(axis=0)
    U, S, Vt = np.linalg.svd(X - mean, full_matrices=False)
    var = S ** 2 / max(np.sum(S ** 2), 1e-12)
    return (X - mean) @ Vt[:n].T, Vt[:n], var[:n], mean


def unit_rows(X):
    X = np.asarray(X, np.float64)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def cross_state_cosine(X, labels, states, names):
    """Mean cosine between label a at state i and label b at state j != i."""
    U = unit_rows(X)
    labels, states = np.asarray(labels), np.asarray(states)
    M = np.full((len(names), len(names)), np.nan)
    for a, na in enumerate(names):
        ia = np.flatnonzero(labels == na)
        for b, nb in enumerate(names):
            ib = np.flatnonzero(labels == nb)
            if len(ia) == 0 or len(ib) == 0:
                continue
            C = U[ia] @ U[ib].T
            other = states[ia][:, None] != states[ib][None, :]
            if other.any():
                M[a, b] = float(C[other].mean())
    return M


def nearest_centroid_accuracy(X, labels, groups):
    """Leave-one-episode-out nearest-centroid (cosine) classification accuracy."""
    U = unit_rows(X)
    labels, groups = np.asarray(labels), np.asarray(groups)
    names = sorted(set(labels.tolist()))
    correct, total = 0, 0
    for g in np.unique(groups):
        test, train = groups == g, groups != g
        if not train.any():
            continue
        cents = []
        for n in names:
            m = train & (labels == n)
            cents.append(U[m].mean(axis=0) if m.any() else np.zeros(U.shape[1]))
        pred = np.asarray(names)[np.argmax(U[test] @ unit_rows(np.stack(cents)).T, axis=1)]
        correct += int(np.sum(pred == labels[test]))
        total += int(test.sum())
    return correct / total if total else float("nan"), 1.0 / max(len(names), 1)


def matplotlib_or_none():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        return None
