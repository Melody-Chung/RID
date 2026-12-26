"""Per-case control metrics (numpy only; shared by run_probe and analyze_probe).

All displacements are measured against the BASE branch from the same
simulator state, so the policy's own motion cancels out:
    disp = hand_end(edited branch) - hand_end(base branch)      [metres]
"""

from __future__ import annotations

import numpy as np

from rid.directions import CANONICAL, NONE, direction_vector

ACTION_SCALE = 0.01   # MetaWorld: mocap delta = action * 1/100 per step


def case_metrics(direction: str, alpha: float, disp: np.ndarray, exec_steps: int,
                 action_scale: float | None = ACTION_SCALE) -> dict:
    disp = np.asarray(disp, np.float64)
    if not np.isfinite(disp).all():
        return dict(proj=np.nan, perp=np.nan, cos=np.nan, hit=np.nan, gain=np.nan, disp_norm=np.nan)
    norm = float(np.linalg.norm(disp))
    if direction == NONE:
        return dict(proj=np.nan, perp=norm, cos=np.nan, hit=np.nan, gain=np.nan, disp_norm=norm)
    d = direction_vector(direction).astype(np.float64)
    proj = float(disp @ d)
    perp = float(np.linalg.norm(disp - proj * d))
    units = np.stack([direction_vector(n) for n in CANONICAL])
    if len(direction) == 2:   # single axis: "did it move most along the asked axis?"
        hit = float(CANONICAL[int(np.argmax(units @ disp))] == direction)
    else:                     # diagonal: positive cosine above 0.7 counts
        hit = float(norm > 0 and proj / norm > 0.7)
    commanded = alpha * exec_steps * action_scale if action_scale is not None else np.nan
    return dict(proj=proj, perp=perp, cos=proj / norm if norm > 1e-9 else np.nan, hit=hit,
                gain=proj / commanded if commanded > 0 else np.nan, disp_norm=norm)


def summarize(rows: list[dict], keys=("editor", "alpha")) -> list[dict]:
    """Group rows (dicts with metric fields) and average."""
    groups: dict = {}
    for r in rows:
        if r["direction"] == NONE:
            continue
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = []
    for k, rs in sorted(groups.items(), key=lambda kv: tuple(map(str, kv[0]))):
        def m(f):
            v = np.array([x[f] for x in rs], np.float64)
            return float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
        out.append({**dict(zip(keys, k)), "n": len(rs),
                    "hit_rate": m("hit"), "proj_cm": 100 * m("proj"), "perp_cm": 100 * m("perp"),
                    "cos": m("cos"), "gain": m("gain"), "grip_change": m("grip_change"),
                    "recon_mse": m("recon_mse"), "clip_frac": m("clip_frac"),
                    "z_dist": m("z_dist"), "latency_ms": m("latency_ms"),
                    "success_after": m("success_after")})
    return out


def format_table(rows: list[dict]) -> str:
    if not rows:
        return "(no rows)"
    cols = list(rows[0].keys())
    def fmt(v):
        if isinstance(v, float):
            return "nan" if not np.isfinite(v) else f"{v:.3f}"
        return str(v)
    w = {c: max(len(c), *(len(fmt(r[c])) for r in rows)) for c in cols}
    line = " | ".join(c.ljust(w[c]) for c in cols)
    sep = "-|-".join("-" * w[c] for c in cols)
    body = "\n".join(" | ".join(fmt(r[c]).ljust(w[c]) for c in cols) for r in rows)
    return f"{line}\n{sep}\n{body}"


# ---------------------------------------------------------------------------
# 7-DOF motion: translation, rotation and gripper measured against the base branch
# ---------------------------------------------------------------------------

MIN_MOTION = {"translation": 1e-4, "rotation": 1e-3, "gripper": 1e-4}  # m, rad, m


def quat_to_rotvec(q):
    """xyzw quaternion -> rotation vector (axis * angle)."""
    q = np.asarray(q, np.float64)
    q = q / max(np.linalg.norm(q), 1e-12)
    if q[3] < 0:
        q = -q
    s = np.linalg.norm(q[:3])
    if s < 1e-12:
        return np.zeros(3)
    return q[:3] / s * 2 * np.arctan2(s, q[3])


def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz])


def relative_rotation(q_edit, q_base):
    """World-frame rotation vector taking the base orientation to the edited one."""
    qb = np.asarray(q_base, np.float64)
    return quat_to_rotvec(quat_mul(np.asarray(q_edit, np.float64), qb * np.array([-1, -1, -1, 1])))


def gripper_width(qpos):
    qpos = np.asarray(qpos, np.float64)
    return float(qpos[0] - qpos[1]) if qpos.size >= 2 else float(qpos[0])


def motion(obs_edit, obs_base):
    """(translation m, rotation rad, gripper width change m) of edit relative to base."""
    return (np.asarray(obs_edit["robot0_eef_pos"], np.float64) - np.asarray(obs_base["robot0_eef_pos"]),
            relative_rotation(obs_edit["robot0_eef_quat"], obs_base["robot0_eef_quat"]),
            gripper_width(obs_edit["robot0_gripper_qpos"]) - gripper_width(obs_base["robot0_gripper_qpos"]))


def _axis_hit(vec, target, singles, min_motion):
    """Single element: dominant signed axis matches; composite: cosine > 0.7."""
    norm = float(np.linalg.norm(vec))
    if norm < min_motion:
        return 0.0, float(vec @ target / max(np.linalg.norm(target), 1e-12))
    unit = target / np.linalg.norm(target)
    proj = float(vec @ unit)
    if np.count_nonzero(target) == 1:
        axes = np.concatenate([np.eye(3), -np.eye(3)])
        return float(np.allclose(axes[int(np.argmax(axes @ vec))], unit)), proj
    return float(proj / norm > 0.7), proj


def motion_metrics(direction: str, disp, rot_disp, grip_disp) -> dict:
    """Hit and signed projection per action group the direction touches.

    hit = every touched group moves as asked (translation/rotation: dominant
    axis or cosine > 0.7; gripper: width shrinks for +g / grows for -g).
    """
    from rid.directions import action_vector
    v = action_vector(direction).astype(np.float64)
    out, hits = {}, []
    disp, rot_disp = np.asarray(disp, np.float64), np.asarray(rot_disp, np.float64)
    if not (np.isfinite(disp).all() and np.isfinite(rot_disp).all() and np.isfinite(grip_disp)):
        return dict(hit=np.nan)
    if np.any(v[:3]):
        h, p = _axis_hit(disp, v[:3], CANONICAL, MIN_MOTION["translation"])
        out.update(trans_proj=p, trans_perp=float(np.linalg.norm(disp - p * v[:3] / np.linalg.norm(v[:3]))))
        hits.append(h)
    if np.any(v[3:6]):
        h, p = _axis_hit(rot_disp, v[3:6], None, MIN_MOTION["rotation"])
        out.update(rot_proj=p)
        hits.append(h)
    if v[6]:
        closing = v[6] > 0
        moved = abs(grip_disp) >= MIN_MOTION["gripper"]
        hits.append(float(moved and ((grip_disp < 0) == closing)))
        out.update(grip_proj=float(-grip_disp if closing else grip_disp))
    out["hit"] = float(all(h == 1.0 for h in hits))
    return out
