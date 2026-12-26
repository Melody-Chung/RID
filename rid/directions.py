"""Direction vocabulary and reference-chunk editing for the 7-D LIBERO action.

pi0-LIBERO's env action is [dx, dy, dz, rx, ry, rz, gripper] (OSC delta in
the world frame; gripper -1 = open, +1 = close). A direction is a string of
signed element tokens:

    +x -x +y -y +z -z        translation (dims 0-2)
    +rx -rx +ry -ry +rz -rz  rotation (dims 3-5)
    +g -g                    gripper: +g = close, -g = open (dim 6)

Element actions are added together, so a composite such as "+x+z" is the sum
of "+x" and "+z" (direction_templates (composites): "add actions together"), not a renormalized vector.
World axes are not the camera's left/right; check calibration GIFs first.

Segmented directions (chunk_horizon: different things within one chunk) chain
directions with ">", e.g. "+x>+z": the first `segment_steps` chunk steps get
+x, the next `segment_steps` get +z, the last segment runs to the end of the
chunk.

"none" (alpha = 0) returns the base chunk itself (inversion round trip).
"""

from __future__ import annotations

import re

import numpy as np

ENV_DIM = 7
CANONICAL = ("+x", "-x", "+y", "-y", "+z", "-z")
ROTATIONS = ("+rx", "-rx", "+ry", "-ry", "+rz", "-rz")
GRIPPER = ("+g", "-g")
SEVEN_DOF = CANONICAL + ROTATIONS + GRIPPER
NONE = "none"   # alpha=0 round-trip: invert the base chunk itself
HUMAN_NAMES = {
    "+x": "world +x", "-x": "world -x", "+y": "world +y", "-y": "world -y",
    "+z": "up", "-z": "down", "+g": "close gripper", "-g": "open gripper",
}

_AXIS = {"x": 0, "y": 1, "z": 2, "rx": 3, "ry": 4, "rz": 5, "g": 6}
_TOKEN = re.compile(r"([+-])(rx|ry|rz|x|y|z|g)")
_GROUPS = {"translation": slice(0, 3), "rotation": slice(3, 6), "gripper": slice(6, 7)}


def parse(name: str) -> list[tuple[str, str]]:
    tokens = _TOKEN.findall(name)
    if not tokens or "".join(s + a for s, a in tokens) != name:
        raise ValueError(f"bad direction {name!r}; use e.g. '+x', '-rz', '+g', '+x+z'")
    return tokens


def segments(name: str) -> list[str]:
    """'+x>+z' -> ['+x', '+z']; a plain direction is one segment."""
    parts = name.split(">")
    for p in parts:
        parse(p)
    return parts


def action_vector(name: str) -> np.ndarray:
    """7-D sum of element actions: '+x' -> e_0, '+x+z' -> e_0 + e_2 (not normalized)."""
    v = np.zeros(ENV_DIM, dtype=np.float32)
    for sign, axis in parse(name):
        v[_AXIS[axis]] += 1.0 if sign == "+" else -1.0
    if not np.any(v):
        raise ValueError(f"direction {name!r} cancels out")
    return v


def elements(name: str) -> list[str]:
    """'+x+z' -> ['+x', '+z'] (the element actions a composite is built from)."""
    return [s + a for s, a in parse(name)]


def group_of(name: str) -> str:
    """translation / rotation / gripper, or 'mixed' for composites across groups."""
    v = action_vector(name)
    used = [g for g, sl in _GROUPS.items() if np.any(v[sl])]
    return used[0] if len(used) == 1 else "mixed"


def direction_vector(name: str) -> np.ndarray:
    """Unit 3-vector of the translational part ('+x+z' -> [0.707, 0, 0.707])."""
    v = action_vector(name)[:3]
    n = np.linalg.norm(v)
    if n == 0:
        raise ValueError(f"direction {name!r} has no translation component")
    return v / n


def one_hot(name: str) -> np.ndarray:
    """Six-way one-hot for canonical directions (zeros for anything else)."""
    oh = np.zeros(len(CANONICAL), dtype=np.float32)
    if name in CANONICAL:
        oh[CANONICAL.index(name)] = 1.0
    return oh


def _edit_rows(ref, rows, name, alpha, mode):
    """Edit rows of ref in place for one (non-segmented) direction; return clip mask info."""
    v = action_vector(name)
    moved = np.flatnonzero(v[:6])
    clipped_entries, total = 0, 0
    if len(moved):
        cur = ref[rows][:, moved]
        raw = cur + alpha * v[moved] if mode == "offset" else np.broadcast_to(alpha * v[moved], cur.shape)
        clip = np.clip(raw, -1.0, 1.0)
        clipped_entries += int(np.sum(np.abs(raw - clip) > 1e-6))
        total += raw.size
        block = ref[rows]
        block[:, moved] = clip
        ref[rows] = block
    if v[6]:
        # The gripper is effectively binary: set it to close (+1) or open (-1).
        ref[rows, 6] = 1.0 if v[6] > 0 else -1.0
    return clipped_entries, total


def edit_env_chunk(base_env: np.ndarray, name: str, alpha: float, mode: str = "offset",
                   segment_steps: int = 5) -> tuple[np.ndarray, float]:
    """Reference chunk for direction `name` with strength `alpha`.

    offset   a_d <- a_d + alpha * v_d   ("same motion, a bit more <dir>")
    replace  a_d <- alpha * v_d         (pure motion along the edited dims)
    Only the dims a direction touches change. Translation/rotation are clipped
    to [-1, 1]; the gripper is set to +-1. Returns (ref_chunk, clip_fraction):
    the share of edited translation/rotation entries that hit the box.
    """
    if name == NONE:
        return np.array(base_env, dtype=np.float32, copy=True), 0.0
    if mode not in ("offset", "replace"):
        raise ValueError(f"unknown edit mode {mode!r}")
    ref = np.array(base_env, dtype=np.float32, copy=True)
    parts = segments(name)
    H = len(ref)
    clipped, total = 0, 0
    for i, part in enumerate(parts):
        start = i * segment_steps if len(parts) > 1 else 0
        stop = H if i == len(parts) - 1 else min(H, (i + 1) * segment_steps)
        if start >= H:
            raise ValueError(f"segment {i} of {name!r} starts beyond the chunk (H={H})")
        c, t = _edit_rows(ref, np.arange(start, stop), part, alpha, mode)
        clipped, total = clipped + c, total + t
    return ref, (clipped / total if total else 0.0)


def segment_rows(name: str, H: int, segment_steps: int = 5) -> list[tuple[str, int, int]]:
    """[(direction, start, stop), ...] matching edit_env_chunk's segmentation."""
    parts = segments(name)
    if len(parts) == 1:
        return [(parts[0], 0, H)]
    return [(p, i * segment_steps, H if i == len(parts) - 1 else min(H, (i + 1) * segment_steps))
            for i, p in enumerate(parts)]


def direction_from_displacement(disp: np.ndarray) -> str:
    """Which canonical direction best explains a measured 3D displacement."""
    units = np.stack([direction_vector(n) for n in CANONICAL])
    return CANONICAL[int(np.argmax(units @ np.asarray(disp, dtype=np.float32)))]
