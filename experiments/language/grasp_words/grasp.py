"""grasp_words shared code: scripted grasps of a known mode (no policy) and the grasp-mode classifier.

Conventions (checked in LIBERO, robosuite OSC_POSE, delta mode): action[:3] * 5 cm and action[3:6] * 0.5 rad
per unit; the rotation delta is a world-frame axis-angle applied as G = Rot(delta) @ R. At reset the gripper
points down (approach axis = site z column) and the fingers open along world y.

Modes
  top      hover above the object, descend vertically, close, lift
  lateral  gripper pointing down; descend BESIDE the object to grasp height, slide in horizontally along u
           (u perpendicular to the finger axis, so the object passes between the open fingers), close, lift
  side     gripper pitched 90 deg about its finger axis so it points along u (horizontal); rotate at a safe
           height, descend beside the object, approach along u at mid-height, close, lift

Classifier (works on any per-step trajectory, policy or scripted): at the first close command near an object,
  tilt   angle between the approach axis and world down (axis calibrated at reset)
  entry  hand height above the final grasp height when the hand last entered the object footprint
  label  side (tilt >= 60), oblique (30-60), else lateral (entry <= 3 cm) or top
"""

import numpy as np

from rid.probe import execute_traj

DOWN = np.array([0.0, 0.0, -1.0])
POS_UNIT, ROT_UNIT = 0.05, 0.5          # m and rad per action unit (OSC output_max)
TILT_SIDE, TILT_OBLIQUE, ENTRY_LATERAL = 60.0, 30.0, 3.0
FOOT_MARGIN = 2.0                        # cm beyond the object half-extent = outside the footprint
NEAR_XY, NEAR_Z = 3.0, 4.0               # cm: a close command counts as a grasp attempt on this object


# ---------------------------------------------------------------- rotations
def quat_to_mat(q):
    """xyzw quaternion -> rotation matrix."""
    x, y, z, w = np.asarray(q, np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rot(axis, angle):
    a = np.asarray(axis, np.float64)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def rotvec(R):
    """Log map: rotation matrix -> axis * angle."""
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    angle = np.arccos(c)
    if angle < 1e-7:
        return np.zeros(3)
    if angle > np.pi - 1e-4:
        w, v = np.linalg.eig(R)
        axis = np.real(v[:, np.argmin(np.abs(w - 1))])
        return axis / np.linalg.norm(axis) * angle
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(angle))
    return axis * angle


def approach_calib(R):
    """(column, sign) of the frame axis that points down at reset."""
    dots = R.T @ DOWN
    col = int(np.argmax(np.abs(dots)))
    return col, float(np.sign(dots[col]))


def tilt_deg(R, calib):
    col, sign = calib
    return float(np.degrees(np.arccos(np.clip(sign * R[:, col] @ DOWN, -1, 1))))


# ---------------------------------------------------------------- scene geometry (cm)
def object_geometry(env, names):
    """Per object: AABB half-extent and the offset of the AABB centre from the body origin (cm), from the
    collision boxes (LIBERO objects collide through boxes; other geom types fall back to rbound)."""
    bodies = env.call("scene")["bodies"]
    out = {}
    for name in names:
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for g in env.call("geoms", [name]):
            if not g["collide"]:
                continue
            if g["type"] == 6:
                c = np.array([[a, b, d] for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)]) * g["size"]
                pts = g["pos"] + c @ g["mat"].T
            else:
                pts = np.stack([g["pos"] - g["rbound"], g["pos"] + g["rbound"]])
            lo, hi = np.minimum(lo, pts.min(0)), np.maximum(hi, pts.max(0))
        if not np.all(np.isfinite(lo)):
            continue
        lo, hi, body = lo * 100, hi * 100, np.asarray(bodies[name]) * 100
        out[name] = dict(half=(hi - lo) / 2, offset=(lo + hi) / 2 - body)
    return out


def object_boxes(bodies_m, geom):
    """Current AABBs (cm) from body positions (m) and object_geometry() (ignores object rotation)."""
    boxes = {}
    for name, g in geom.items():
        if name in bodies_m:
            c = np.asarray(bodies_m[name]) * 100 + g["offset"]
            boxes[name] = dict(center=c, lo=c - g["half"], hi=c + g["half"], r=float(np.max(g["half"][:2])))
    return boxes


def finger_axis(env):
    """Horizontal unit vector from the left to the right finger (world)."""
    pos = {}
    for g in env.call("geoms", ["gripper0_leftfinger", "gripper0_rightfinger"]):
        pos.setdefault(g["body"], []).append(g["pos"])
    left = np.mean(pos["gripper0_leftfinger"], 0)
    right = np.mean(pos["gripper0_rightfinger"], 0)
    d = (right - left) * [1, 1, 0]
    return d / np.linalg.norm(d)


# ---------------------------------------------------------------- scripted controller
class Scripted:
    """Pure P-controller on the controller site pose; one simulator step per call; records everything."""

    def __init__(self, env, frames=False, gif_stride=2, callback=None):
        self.env, self.frames, self.gif_stride, self.callback = env, frames, gif_stride, callback
        self.rows, self.actions, self.images, self.phases = [], [], [], []
        self.t, self.obs, self.phase = 0, None, "start"
        self.log = []

    def pose(self):
        info = self.env.call("inspect_action")
        return np.asarray(info["position"]), np.asarray(info["rotation"])

    def step(self, a):
        if self.callback is not None:
            self.callback(self)
        obs, images, rows = execute_traj(self.env, a[None].astype(np.float32), self.frames)
        self.obs = obs
        self.rows.append(rows[0])
        self.actions.append(a.astype(np.float32))
        self.phases.append(self.phase)
        if self.frames and self.t % self.gif_stride == 0:
            self.images.extend(images)
        self.t += 1

    def goto(self, phase, pos, R, grip, tol=0.004, rtol=0.05, max_steps=80, vmax=0.6, wmax=0.6, stall=15):
        """Drive the site to (pos [m], R) with the gripper command held at grip. Returns reached flag."""
        self.phase = phase
        best, since = np.inf, 0
        for _ in range(max_steps):
            p, Rc = self.pose()
            e, w = pos - p, rotvec(R @ Rc.T) if R is not None else np.zeros(3)
            err = np.linalg.norm(e) + 0.05 * np.linalg.norm(w)      # m + (m per rad)
            best, since = (err, 0) if err < best - 1e-3 else (best, since + 1)
            if since >= stall:                                      # blocked (contact / limits): give up here
                break
            if np.linalg.norm(e) < tol and np.linalg.norm(w) < rtol:
                self.log.append(dict(phase=phase, reached=True, t=self.t, **self.joint_margin()))
                return True
            a = np.zeros(7)
            a[:3] = np.clip(e / POS_UNIT, -vmax, vmax)
            a[3:6] = np.clip(w / ROT_UNIT, -wmax, wmax)
            a[6] = grip
            self.step(a)
        p, Rc = self.pose()
        self.log.append(dict(phase=phase, reached=False, t=self.t, pos_err_cm=float(100 * np.linalg.norm(pos - p)),
                             rot_err_deg=float(np.degrees(np.linalg.norm(rotvec(R @ Rc.T)))) if R is not None else 0.0,
                             **self.joint_margin()))
        return False

    def joint_margin(self):
        """Smallest distance (deg) of any arm joint to its limit, and which joint."""
        j = self.env.call("robot_joints")
        lo, hi = j["range"][:, 0], j["range"][:, 1]
        m = np.minimum(j["qpos"] - lo, hi - j["qpos"])
        i = int(np.argmin(m))
        return dict(joint_margin_deg=float(np.degrees(m[i])), joint=j["names"][i])

    def hold(self, phase, grip, n):
        self.phase = phase
        p, R = self.pose()
        for _ in range(n):
            pc, Rc = self.pose()
            a = np.zeros(7)
            a[:3] = np.clip((p - pc) / POS_UNIT, -0.6, 0.6)
            a[3:6] = np.clip(rotvec(R @ Rc.T) / ROT_UNIT, -0.6, 0.6)
            a[6] = grip
            self.step(a)


MIN_CLEAR, REACH = 5.0, (30.0, 72.0)     # cm (task 58 at 23 cm: robot0_joint4 at its limit)


# Preference order from the Phase 0c trial runs: tan+ reached every waypoint for side grasps; radial (pointing
# away from the base) puts robot0_joint6 at its lower limit for any pitch >= 60 deg.
DIRECTIONS = ("tan+", "tan-", "back", "radial")


def choose_direction(boxes, target, base_xy, standoff, order=DIRECTIONS):
    """Horizontal approach direction u relative to the robot base: radial (pointing away from the base), back
    (from the far side, pointing toward the base), tan+ / tan- (from the side, z x radial and its negative).
    The first entry of `order` whose path pre-grasp -> object keeps MIN_CLEAR cm from the other objects and
    whose pre-grasp point is within REACH of the base is used; otherwise the one with the most clearance.
    (Phase 0c: pointing radially away puts robot0_joint6 at its lower limit for pitched grasps.)"""
    o = boxes[target]
    radial = (o["center"] - np.array([*base_xy, o["center"][2]])) * [1, 1, 0]
    radial = radial / np.linalg.norm(radial)
    tan = np.cross([0, 0, 1.0], radial)
    dirs = {"radial": radial, "back": -radial, "tan+": tan, "tan-": -tan}
    scored = []
    for name in order:
        u = dirs[name]
        ru = float(np.abs(o["hi"] - o["lo"]) @ np.abs(u)) / 2
        pre = o["center"] - u * (ru + standoff)
        reach = float(np.linalg.norm(pre[:2] - base_xy))
        path = [pre + s * (o["center"] - pre) for s in np.linspace(0, 0.8, 6)]
        clear = min((np.linalg.norm((p - b["center"])[:2]) - b["r"] for k, b in boxes.items() if k != target
                     for p in path), default=99.0)
        ok = clear >= MIN_CLEAR and REACH[0] <= reach <= REACH[1]
        scored.append((ok, clear, name, u, ru, pre, reach))
    pick = next((s for s in scored if s[0]), max(scored, key=lambda s: s[1]))
    return dict(name=pick[2], u=pick[3], ru=pick[4], pre=pick[5], clearance_cm=float(pick[1]), reach_cm=pick[6],
                feasible=bool(pick[0]))


def yaw_to(f0, u):
    """Yaw (rad, |yaw| <= 90 deg; the fingers are symmetric) that turns finger axis f0 perpendicular to u."""
    f = np.cross([0, 0, 1.0], u)
    psi = np.arctan2(np.cross(f0, f)[2], f0 @ f)
    if psi > np.pi / 2:
        psi -= np.pi
    elif psi < -np.pi / 2:
        psi += np.pi
    return float(psi)


def run_scripted(env, mode, target, geom, base_xy, obs0=None, frames=False, callback=None, standoff=6.0,
                 side_standoff=8.0, safe=10.0, lift=15.0, side_clear=4.5, side_frac=0.5, stop_before_close=False,
                 pitch_deg=90.0, order=DIRECTIONS, below_top=2.5):
    """Scripted grasp of `target` with the given mode from the current state. All plan quantities in cm.
    callback(sc) runs before every simulator step (sc.obs = the current observation, sc.phase, sc.t)."""
    sc = Scripted(env, frames, callback=callback)
    sc.obs = obs0
    boxes = object_boxes(env.call("scene")["bodies"], geom)
    o = boxes[target]
    c, lo, hi = o["center"], o["lo"], o["hi"]
    p0, R0 = sc.pose()
    f0 = finger_axis(env)
    # hand (site) height for top / lateral grasps: the palm sits ~4.5 cm above the site, so a lateral slide needs
    # below_top <= 2.5 cm to clear the object top (Phase 0c, ketchup lateral: 4 cm 1/10, 3 cm 1/5, 2.5 cm 5/5)
    z_top = max(c[2] + 1.0, hi[2] - below_top)
    z_safe = hi[2] + safe
    plan = dict(mode=mode, target=target, z_top=z_top, z_safe=z_safe)
    m = lambda v: np.asarray(v, np.float64) / 100.0              # cm -> m
    if mode == "top":
        R = R0
        sc.goto("rise", m([p0[0] * 100, p0[1] * 100, max(z_safe, p0[2] * 100)]), R, -1)
        sc.goto("move", m([c[0], c[1], z_safe]), R, -1)
        sc.goto("descend", m([c[0], c[1], z_top]), R, -1, vmax=0.4)
        z_g = z_top
    else:
        d = choose_direction(boxes, target, base_xy, side_standoff if mode == "side" else standoff, order)
        u = d["u"]
        plan.update(u=u.tolist(), direction=d["name"], clearance_cm=d["clearance_cm"], reach_cm=d["reach_cm"],
                    direction_feasible=d["feasible"])
        yaw = yaw_to(f0, u)                                     # finger axis perpendicular to u
        R_yaw = rot([0, 0, 1], yaw) @ R0
        f = rot([0, 0, 1], yaw) @ f0
        if mode == "lateral":
            R, z_g = R_yaw, z_top
        else:
            col, sign = approach_calib(R0)
            a0 = sign * R_yaw[:, col]
            p = np.radians(pitch_deg)
            th = max((p, -p), key=lambda t: rot(f, t) @ a0 @ u)
            R = rot(f, th) @ R_yaw
            z_g = float(np.clip(lo[2] + side_frac * (hi[2] - lo[2]), lo[2] + side_clear, hi[2] - 1.5))
        plan.update(yaw_deg=float(np.degrees(yaw)), z_grasp=z_g, pitch_deg=pitch_deg if mode == "side" else 0.0)
        pre = d["pre"]
        sc.goto("rise", m([p0[0] * 100, p0[1] * 100, max(z_safe, p0[2] * 100)]), R0, -1)
        sc.goto("move", m([pre[0], pre[1], z_safe]), R, -1, max_steps=100)
        sc.goto("descend", m([pre[0], pre[1], z_g]), R, -1, vmax=0.4)
        sc.goto("approach", m([c[0], c[1], z_g]), R, -1, vmax=0.3)
    plan["reached"] = sc.log[:]
    if stop_before_close:
        return sc, plan
    sc.hold("close", 1, 12)
    p, Rc = sc.pose()
    sc.goto("lift", np.array([p[0], p[1], p[2] + lift / 100]), Rc, 1, max_steps=60, vmax=0.4)
    sc.hold("hold", 1, 4)
    return sc, plan


# ---------------------------------------------------------------- classifier
def close_events(grip):
    g = np.asarray(grip) > 0
    return [t for t in range(len(g)) if g[t] and (t == 0 or not g[t - 1])]


def classify(rows, grip, boxes_at, calib, exclude=("basket", "tray", "plate", "bowl")):
    """rows (T, 8) [eef pos m, quat xyzw, width]; grip (T,) commanded gripper; boxes_at(t) -> object_boxes at t.
    First close command with the hand within an object's footprint (+NEAR_XY) and height range (+NEAR_Z)."""
    rows = np.asarray(rows, np.float64)
    hand = rows[:, :3] * 100
    for tc in close_events(grip):
        boxes = boxes_at(tc)
        cand = []
        for k, b in boxes.items():
            if any(x in k for x in exclude):
                continue
            dxy = np.linalg.norm((hand[tc] - b["center"])[:2])
            if dxy < b["r"] + NEAR_XY and b["lo"][2] - NEAR_Z < hand[tc, 2] < b["hi"][2] + NEAR_Z:
                cand.append((dxy, k))
        if not cand:
            continue
        dxy, k = min(cand)
        b = boxes[k]
        R = quat_to_mat(rows[tc, 3:7])
        tilt = tilt_deg(R, calib)
        outside = [t for t in range(tc) if np.linalg.norm((hand[t] - b["center"])[:2]) > b["r"] + FOOT_MARGIN]
        if outside:
            entry = float(hand[outside[-1], 2] - hand[tc, 2])
        else:
            entry = float(hand[0, 2] - hand[tc, 2])
        if tilt >= TILT_SIDE:
            label = "side"
        elif tilt >= TILT_OBLIQUE:
            label = "oblique"
        else:
            label = "lateral" if entry <= ENTRY_LATERAL else "top"
        return dict(t_close=int(tc), object=k, dist_xy_cm=float(dxy), tilt_deg=tilt, entry_dz_cm=entry,
                    label=label, n_close_events=len(close_events(grip)))
    return dict(t_close=None, object=None, dist_xy_cm=None, tilt_deg=None, entry_dz_cm=None, label="none",
                n_close_events=len(close_events(grip)))
