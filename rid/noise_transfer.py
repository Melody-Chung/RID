"""Frozen, observation-independent direction noise templates from probe data.

Training uses stored z_direction - z_none only. Test candidates use fresh
Gaussian noise plus a frozen template; this module never calls inversion.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from rid.directions import NONE, SEVEN_DOF, action_vector, edit_env_chunk
from rid.action_execution import ACTION_EXECUTION, require_current_execution

SHUFFLE = {"+x": "+y", "-x": "-y", "+y": "+z", "-y": "-z", "+z": "+x", "-z": "-x"}


def shuffle_map(directions):
    """Wrong-label control: shift each direction two places in a fixed order, which keeps
    the sign and moves to another axis (identical to SHUFFLE for the six canonical ones)."""
    order = sorted(set(directions), key=lambda d: (SEVEN_DOF.index(d) if d in SEVEN_DOF else len(SEVEN_DOF), d))
    if len(order) < 2:
        raise ValueError("The shuffled control needs at least two directions")
    shift = 2 if len(order) > 2 else 1
    return {d: order[(i + shift) % len(order)] for i, d in enumerate(order)}
EDITORS = ("baseline", "direct", "transfer", "naive", "shuffled", "random")
ENV_DIM = 7


def naive_delta(template, direction):
    """No-inversion control: push the noise dims that line up with the asked action dims
    (unit 7-D direction on every chunk row, zero padding dims), scaled to the template's
    norm on those same 7 dims. If this steers as well as `transfer`, the inverted template
    adds nothing beyond the near-identity noise-dim d <-> action-dim d map."""
    delta = np.zeros_like(template)
    d = min(ENV_DIM, template.shape[-1])
    v = action_vector(direction)[:d]
    if not np.any(v):
        return delta
    delta[:, :d] = v / np.linalg.norm(v)
    delta *= np.linalg.norm(template[:, :d]) / max(float(np.linalg.norm(delta)), 1e-12)
    return delta


def fit_templates(source, method="inv:flowdagger"):
    """Mean over training states, separately for each direction and alpha."""
    source = Path(source).expanduser().resolve()
    with np.load(source, allow_pickle=False) as archive:
        s = {k[2:]: archive[k] for k in archive.files if k.startswith("s_")}
        c = {k[2:]: archive[k] for k in archive.files if k.startswith("c_")}
        meta = json.loads(str(archive["meta_json"]))
    require_current_execution(meta)
    if meta.get("env_dim") != 7 or meta["args"].get("edit_mode") != "offset":
        raise ValueError("Use an offset-action pi0-LIBERO probe with env_dim=7")
    if method not in meta["editors"]:
        raise ValueError(f"Source does not contain {method}")
    train_seeds = np.unique(s["episode_seed"]).astype(int)
    if len(train_seeds) < 2:
        raise ValueError("Need at least two training episodes")
    controls = {}
    for i in np.flatnonzero((c["editor"] == method) & (c["direction"] == NONE)):
        si = int(c["state_idx"][i])
        if si in controls:
            raise ValueError(f"Duplicate none control for training state {si}")
        controls[si] = c["z"][i]
    values, counts, keys = [], [], []
    source_rows = np.flatnonzero((c["editor"] == method) & (c["direction"] != NONE))
    directions = sorted(set(c["direction"][source_rows].tolist()),
                        key=lambda d: (SEVEN_DOF.index(d) if d in SEVEN_DOF else len(SEVEN_DOF), d))
    if len(directions) < 2:
        raise ValueError("Training source must contain at least two directions")
    alphas = sorted(set(c["alpha"][source_rows].tolist()))
    if not alphas or any(not np.isfinite(a) or a <= 0 for a in alphas):
        raise ValueError("Training alphas must be positive and finite")
    all_states = set(range(len(s["episode_seed"])))
    for direction in directions:
        for alpha in alphas:
            rows = np.flatnonzero((c["editor"] == method) & (c["direction"] == direction)
                                  & (c["alpha"] == alpha))
            states = c["state_idx"][rows].astype(int)
            if len(set(states)) != len(states) or set(states) != all_states:
                raise ValueError(f"Require one {direction}/{alpha:g} example per training state")
            missing = set(states) - controls.keys()
            if missing:
                raise ValueError(f"Missing none controls for training states {sorted(missing)}")
            delta = c["z"][rows] - np.stack([controls[si] for si in states])
            if not np.isfinite(delta).all():
                raise ValueError("Training noise contains nonfinite values")
            values.append(delta.mean(axis=0, dtype=np.float64).astype(np.float32))
            counts.append(len(rows))
            keys.append((direction, alpha))
    templates = np.stack(values)
    if templates.shape[1:] != s["z_base"].shape[1:]:
        raise ValueError("Training noise shapes disagree")
    info = dict(source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                source_method=method, action_execution=ACTION_EXECUTION,
                train_episode_seeds=train_seeds.tolist(),
                train_states=len(all_states), source_args=meta["args"],
                reference="z_direction - z_none, matched by training state and method",
                aggregation="arithmetic mean over training states, separately per direction and alpha",
                template_counts=counts, H=int(templates.shape[1]), D=int(templates.shape[2]))
    return keys, templates, info


def new_episode_seeds(train_seeds, init_count, episodes, seed_start=None, same_task=True):
    """Different seed numbers alone do not prevent reuse of LIBERO init states."""
    if init_count < 1 or episodes < 1:
        raise ValueError("Need positive init_count and episodes")
    blocked = {int(s) % init_count for s in train_seeds} if same_task else set()
    if episodes > init_count - len(blocked):
        raise ValueError(f"Only {init_count - len(blocked)} unseen initial states are available; "
                         "reduce --episodes")
    start = max(train_seeds) + 1 if seed_start is None else seed_start
    if start < 0:
        raise ValueError("seed-start must be nonnegative")
    seeds, used = [], set(blocked)
    for seed in range(start, start + init_count):
        index = seed % init_count
        if index not in used:
            seeds.append(seed)
            used.add(index)
            if len(seeds) == episodes:
                return seeds
    raise RuntimeError("Could not select unseen initial states")


def candidates(backend, ctx, z_base, base_actions, keys, templates, controls_seed):
    """Build every test branch with denoise only; no target-state fitting."""
    by_key = {key: template for key, template in zip(keys, templates)}
    wrong = shuffle_map([k[0] for k in keys])
    rng = np.random.default_rng(controls_seed)
    requests, noises, pending = [], [], []
    for direction, alpha in keys:
        reference, clip = edit_env_chunk(base_actions, direction, alpha, "offset")
        template = by_key[(direction, alpha)]
        random_delta = rng.standard_normal(z_base.shape).astype(np.float32)
        random_delta *= np.linalg.norm(template) / max(float(np.linalg.norm(random_delta)), 1e-12)
        naive = naive_delta(template, direction)
        options = [
            ("baseline", z_base, np.zeros_like(template), NONE),
            ("direct", None, None, direction),
            ("transfer", z_base + template, template, direction),
            ("naive", z_base + naive, naive, direction),
            ("shuffled", z_base + by_key[(wrong[direction], alpha)],
             by_key[(wrong[direction], alpha)], wrong[direction]),
            ("random", z_base + random_delta, random_delta, NONE),
        ]
        for editor, noise, delta, applied_direction in options:
            request = dict(editor=editor, direction=direction, alpha=float(alpha),
                           applied_direction=applied_direction, ref=reference, clip_frac=clip,
                           z=noise, noise_delta=delta)
            if editor == "direct":
                request["actions"] = reference
            elif editor == "baseline":
                request["actions"] = base_actions
            else:
                pending.append(len(requests))
                noises.append(noise)
            requests.append(request)
    decoded = backend.denoise(ctx, np.stack(noises))
    for i, internal in zip(pending, decoded):
        requests[i]["actions"] = backend.to_env(internal, ctx.state)
    for request in requests:
        if not np.isfinite(request["actions"]).all():
            raise FloatingPointError(f"Nonfinite actions for {request['editor']}")
    return requests
