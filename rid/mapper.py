"""Untrained command -> noise mapper for pi0-LIBERO (vlm_planner).

A command segment is a short text such as

    "dx+3cm 5step"            hand 3 cm further along world +x than pi0 would go, over 5 steps
    "dy-2cm dz+1cm 8step"     several axes at once (direction_templates (composites): roughly additive)
    "rz+15deg 10step"         rotation offsets in degrees (world axes)
    "grip=close 5step"        gripper (close / open)
    "10step"                  no offset: let pi0 run on its own for 10 steps

Semantics: the offset is added ON TOP of pi0's own motion (noise steering cannot replace it).

Mapping (no learned parameters; every constant is read from the direction_templates probe):
  1. amount over N steps -> env-action offset per step  u_d = amount / (N * unit_per_step[d])
     unit_per_step = displacement per env-action unit per executed step (direction_templates `direct` arm).
  2. u_d -> noise push on noise dim d, the same on every chunk row (row_profile: "same push on every
     row" predicts the inverted templates best, R^2 ~0.89), magnitude interpolated through the
     early-row (executed rows 0-9) mean of the direction_templates FlowDAgger templates at alpha 0.25 and 0.5,
     separately for + and - (the response is sublinear, so two points per sign).
  3. Noise dims >= 7 (padding) are left alone; the result is added to fresh N(0, I) noise.
Gripper: close = the direction_templates '+g' template's push on dim 6; open = its negative (open is untested
in direction_templates because the gripper was always open there).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re

import numpy as np

AXES = ("x", "y", "z", "rx", "ry", "rz")
DIM = {a: i for i, a in enumerate(AXES)}
ENV_DIM = 7
_TERM = re.compile(r"^(?:d?(x|y|z)|(rx|ry|rz))([+-]\d+(?:\.\d+)?)(cm|mm|m|deg)$")
_STEPS = re.compile(r"^(\d+)\s*steps?$")
_GRIP = re.compile(r"^(?:grip(?:per)?\s*=?\s*)?(open|close)$")


@dataclass
class Segment:
    text: str
    steps: int
    offsets: dict = field(default_factory=dict)   # axis -> cm (translation) or deg (rotation)
    grip: str | None = None                       # "open" / "close" / None

    def as_dict(self):
        return dict(text=self.text, steps=self.steps, offsets=self.offsets, grip=self.grip)


def parse_segment(text: str, max_steps: int = 25) -> Segment:
    """'dx+3cm dz-1cm 5step' -> Segment. Raises ValueError with a readable message."""
    raw = text.strip().strip("()[]").replace(",", " ")
    raw = re.sub(r"\s+(steps?)\b", r"\1", raw, flags=re.I)          # "5 step" -> "5step"
    raw = re.sub(r"\b(d?[xyz]|r[xyz])\s*([+-])\s*(?=\d)", r"\1\2", raw, flags=re.I)  # "dx + 3" -> "dx+3"
    raw = re.sub(r"(\d)\s+(cm|mm|deg|m)\b", r"\1\2", raw, flags=re.I)  # "3 cm" -> "3cm"
    raw = re.sub(r"grip(?:per)?\s*[=:]?\s*", "grip=", raw, flags=re.I)
    tokens = raw.lower().split()
    steps, offsets, grip = None, {}, None
    for tok in tokens:
        if m := _STEPS.match(tok):
            steps = int(m.group(1))
        elif m := _GRIP.match(tok):
            grip = m.group(1)
        elif m := _TERM.match(tok):
            axis = m.group(1) or m.group(2)
            value, unit = float(m.group(3)), m.group(4)
            if axis in ("x", "y", "z"):
                if unit == "deg":
                    raise ValueError(f"{tok!r}: translation needs cm/mm/m")
                value *= {"cm": 1.0, "mm": 0.1, "m": 100.0}[unit]
            elif unit != "deg":
                raise ValueError(f"{tok!r}: rotation needs deg")
            offsets[axis] = offsets.get(axis, 0.0) + value
        else:
            raise ValueError(f"cannot parse {tok!r} in {text!r}; use e.g. 'dx+3cm dz-1cm 5step', "
                             "'rz+10deg 5step', 'grip=close 5step', '10step'")
    if steps is None:
        raise ValueError(f"{text!r}: missing step count such as '5step'")
    if not 1 <= steps <= max_steps:
        raise ValueError(f"{text!r}: steps must be in [1, {max_steps}]")
    return Segment(text=text.strip(), steps=steps, offsets=offsets, grip=grip)


def calibrate(probe_path, method="inv:flowdagger", early_rows=10):
    """Mapper constants from a direction_templates probe (direct + inverted single-DOF edits), or from the JSON saved from one
    (rid/assets/pi0_libero_mapper.json, the default everywhere)."""
    if str(probe_path).endswith(".json"):
        return json.loads(Path(probe_path).expanduser().read_text())
    a = np.load(Path(probe_path).expanduser(), allow_pickle=False)
    meta = json.loads(str(a["meta_json"]))
    exec_steps = int(meta["args"]["exec_steps"])
    ed, dr, al, si = a["c_editor"], a["c_direction"], a["c_alpha"], a["c_state_idx"]
    z_none = {int(si[i]): a["c_z"][i] for i in np.flatnonzero((ed == method) & (dr == "none"))}
    alphas = sorted(float(x) for x in np.unique(al[(ed == method) & (dr != "none")]))
    calib = dict(source=str(probe_path), method=method, exec_steps=exec_steps, alphas=alphas,
                 early_rows=early_rows, axes={})
    for d, axis in enumerate(AXES):
        for sign in "+-":
            name = sign + axis
            per_step, noise = [], []
            for alpha in alphas:
                rows = np.flatnonzero((ed == "direct") & (dr == name) & (al == alpha))
                if d < 3:
                    moved = np.median(np.abs(a["c_disp"][rows][:, d])) * 100.0            # cm
                else:
                    moved = np.degrees(np.median(np.abs(a["c_rot_disp"][rows][:, d - 3])))  # deg
                per_step.append(moved / (alpha * exec_steps))
                rows = np.flatnonzero((ed == method) & (dr == name) & (al == alpha))
                dz = np.stack([a["c_z"][i] - z_none[int(si[i])] for i in rows])
                noise.append(float(abs(dz[:, :early_rows, d].mean())))
            calib["axes"][name] = dict(unit_per_step=float(np.mean(per_step)), alphas=alphas, noise=noise,
                                       unit="cm" if d < 3 else "deg")
    rows = np.flatnonzero((ed == method) & (dr == "+g"))
    dz = np.stack([a["c_z"][i] - z_none[int(si[i])] for i in rows])
    calib["grip_noise"] = float(abs(dz[:, :early_rows, 6].mean()))
    return calib


class NoiseMapper:
    """Segment -> (H, D) noise delta. Holds only the calibration table (no training)."""

    def __init__(self, calib, H, D, max_units=0.6, max_steps=25):
        self.calib, self.H, self.D = calib, H, D
        self.max_units, self.max_steps = max_units, max_steps

    def units_per_step(self, seg: Segment):
        """env-action offset per step for each axis (before the speed limit)."""
        u = np.zeros(6, np.float64)
        for axis, amount in seg.offsets.items():
            c = self.calib["axes"][("+" if amount >= 0 else "-") + axis]
            u[DIM[axis]] = amount / (seg.steps * c["unit_per_step"])
        return u

    def plan(self, seg: Segment) -> tuple[Segment, np.ndarray, dict]:
        """Respect the speed limit by stretching the segment (same distance, more steps)."""
        u = self.units_per_step(seg)
        peak = float(np.abs(u).max()) if u.size else 0.0
        info = dict(requested_steps=seg.steps, stretched=False)
        if peak > self.max_units:
            new_steps = int(np.ceil(seg.steps * peak / self.max_units))
            if new_steps > self.max_steps:
                info["clipped"] = True
                new_steps = self.max_steps
            seg = Segment(seg.text, new_steps, dict(seg.offsets), seg.grip)
            u = np.clip(self.units_per_step(seg), -self.max_units, self.max_units)
            info["stretched"] = True
        info["steps"] = seg.steps
        info["units_per_step"] = u.tolist()
        return seg, u, info

    def noise_for_units(self, axis_sign: str, units: float) -> float:
        c = self.calib["axes"][axis_sign]
        xs = np.array([0.0, *c["alphas"]])
        ys = np.array([0.0, *c["noise"]])
        if units <= xs[-1]:
            return float(np.interp(units, xs, ys))
        slope = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])     # extrapolate the last (sublinear) segment
        return float(ys[-1] + slope * (units - xs[-1]))

    def delta(self, seg: Segment, u: np.ndarray, scale=None) -> np.ndarray:
        dz = np.zeros((self.H, self.D), np.float32)
        for d, axis in enumerate(AXES):
            if u[d] != 0:
                sign = "+" if u[d] > 0 else "-"
                k = 1.0 if scale is None else float(scale[d])
                dz[:, d] = (1 if u[d] > 0 else -1) * k * self.noise_for_units(sign + axis, abs(u[d]))
        if seg.grip == "close":
            dz[:, 6] = self.calib["grip_noise"]
        elif seg.grip == "open":
            dz[:, 6] = -self.calib["grip_noise"]
        return dz

    def init_slope(self, d: int, units: float) -> float:
        """Calibration noise-per-unit slope at this magnitude (fallback for the first correction)."""
        sign = "+" if units >= 0 else "-"
        c = self.calib["axes"][sign + AXES[d]]
        x = max(abs(units), 0.1)
        return self.noise_for_units(sign + AXES[d], x) / x

    def solve(self, decode, z_base, base, seg: Segment, u: np.ndarray, n: int, scale=None,
              iters=3, tol_abs=0.03, tol_rel=0.1, zero_leak=True, max_push=8.0, rows=False,
              grip=None):
        if rows:
            return self.solve_rows(decode, z_base, base, seg, u, n, scale, iters, tol_abs, tol_rel,
                                   zero_leak, max_push, grip)
        if grip is not None and seg.grip is None:
            seg = Segment(seg.text, seg.steps, dict(seg.offsets), grip)
        """Closed-loop fit of the push at THIS observation (pi0 forward passes only; no training,
        no inversion). Target: the mean action offset over the executed rows [:n] equals u on the
        commanded axes and 0 on the others (zero_leak), and the gripper action has the asked sign.
        Each axis is corrected with its own secant slope (cross-dim coupling < ~0.3, row_profile, so the
        diagonal iteration converges). Returns (actions, dz, info)."""
        dz = self.delta(seg, u, scale)
        actions = decode(z_base + dz)
        n = max(1, min(n, len(base)))
        target = u.copy()
        active = np.abs(u) > 1e-6 if not zero_leak else np.ones(6, bool)
        prev_dz, prev_got = None, None
        trace = []
        grip_gain = 1.0
        best = None                    # pi0's response is not smooth (mode switches): keep the best iterate
        tol = np.maximum(tol_abs, tol_rel * np.abs(target))
        for it in range(iters + 1):
            got = (actions[:n, :6] - base[:n, :6]).mean(0)
            err = np.where(active, target - got, 0.0)
            grip_mean = float(actions[:n, 6].mean())
            grip_ok = (seg.grip is None or (seg.grip == "close" and grip_mean > 0.5)
                       or (seg.grip == "open" and grip_mean < -0.5))
            score = (0 if grip_ok else 1, float(np.max(np.abs(err) / tol)))
            trace.append(dict(got=got.tolist(), err_max=float(np.abs(err).max()), score=score[1],
                              grip_mean=grip_mean))
            improved = best is None or score < best["score"]
            if improved:
                best = dict(score=score, actions=actions, dz=dz, got=got, grip_ok=grip_ok, it=it)
            if score[0] == 0 and score[1] <= 1.0 or it == iters:
                break
            if not improved:           # overshot into another mode: back off halfway toward the best push
                prev_dz, prev_got = None, None
                dz = best["dz"] + 0.5 * (dz - best["dz"])
                actions = decode(z_base + dz)
                continue
            new = dz.copy()
            for d in range(6):
                if not active[d] or abs(err[d]) <= tol[d]:
                    continue
                slope = None
                if prev_dz is not None:
                    ddz = dz[0, d] - prev_dz[0, d]
                    dgot = got[d] - prev_got[d]
                    if abs(ddz) > 1e-3 and abs(dgot) > 1e-3 and 0 < ddz / dgot < 60:
                        slope = ddz / dgot
                if slope is None:
                    slope = self.init_slope(d, target[d] if abs(target[d]) > 1e-6 else err[d])
                step = float(np.clip(0.8 * err[d] * slope, -2.0, 2.0))   # damped
                new[:, d] = np.clip(dz[:, d] + step, -max_push, max_push)
            if not grip_ok:
                grip_gain = min(grip_gain * 1.5, 3.0)
                new[:, 6] = (1 if seg.grip == "close" else -1) * self.calib["grip_noise"] * grip_gain
            prev_dz, prev_got = dz, got
            dz = new
            actions = decode(z_base + dz)
        info = dict(solve_iters=len(trace) - 1, solve_trace=trace, best_iter=best["it"],
                    final_err_max=float(np.abs(np.where(active, target - best["got"], 0)).max()),
                    final_score=best["score"][1], grip_ok=bool(best["grip_ok"]))
        rows_err = np.where(active[None], target[None] - (best["actions"][:n, :6] - base[:n, :6]), 0.0)
        info["row_rms"] = float(np.sqrt((rows_err ** 2).mean()))
        return best["actions"], best["dz"], info

    def solve_rows(self, decode, z_base, base, seg, u, n, scale, iters, tol_abs, tol_rel, zero_leak,
                   max_push, grip):
        """Row-wise version: EVERY executed row's action offset should equal u (not only the mean),
        so the hand does not swerve inside a segment. The push becomes a per-row profile; corrections
        are smoothed over neighbouring rows because one row's push spreads to +-2 rows (row_profile).
        Rows after the executed ones keep the last executed row's push. Gripper: `grip` (or the
        segment's own grip) is enforced on every executed row."""
        want_grip = seg.grip or grip
        seg_g = Segment(seg.text, seg.steps, dict(seg.offsets), want_grip)
        dz = self.delta(seg_g, u, scale)
        actions = decode(z_base + dz)
        n = max(1, min(n, len(base)))
        active = np.ones(6, bool) if zero_leak else np.abs(u) > 1e-6
        tol = np.maximum(tol_abs, tol_rel * np.abs(u))
        kernel = np.array([0.25, 0.5, 0.25])
        prev_mean_dz, prev_mean_got = None, None
        best, trace, grip_gain = None, [], 1.0
        for it in range(iters + 1):
            got = actions[:n, :6] - base[:n, :6]                       # (n, 6)
            err = np.where(active[None], u[None] - got, 0.0)
            rms = np.sqrt((err ** 2).mean(0))
            g = actions[:n, 6]
            grip_ok = (want_grip is None or (want_grip == "close" and g.min() > 0)
                       or (want_grip == "open" and g.max() < 0))
            score = (0 if grip_ok else 1, float(np.max(rms / tol)))
            trace.append(dict(mean_got=got.mean(0).tolist(), rms=rms.tolist(), score=score[1],
                              grip_min=float(g.min()), grip_max=float(g.max())))
            improved = best is None or score < best["score"]
            if improved:
                best = dict(score=score, actions=actions, dz=dz, got=got, grip_ok=grip_ok, it=it)
            if score[0] == 0 and score[1] <= 1.0 or it == iters:
                break
            if not improved:
                prev_mean_dz = prev_mean_got = None
                dz = best["dz"] + 0.5 * (dz - best["dz"])
                actions = decode(z_base + dz)
                continue
            new = dz.copy()
            mean_got = got.mean(0)
            mean_dz = dz[:n, :6].mean(0)
            for d in range(6):
                if not active[d] or rms[d] <= tol[d]:
                    continue
                slope = None
                if prev_mean_dz is not None:
                    ddz, dgot = mean_dz[d] - prev_mean_dz[d], mean_got[d] - prev_mean_got[d]
                    if abs(ddz) > 1e-3 and abs(dgot) > 1e-3 and 0 < ddz / dgot < 60:
                        slope = ddz / dgot
                if slope is None:
                    ref = u[d] if abs(u[d]) > 1e-6 else err[:, d].mean()
                    slope = self.init_slope(d, ref)
                corr = np.clip(0.8 * slope * err[:, d], -2.0, 2.0)
                if n >= 3:
                    corr = np.convolve(np.pad(corr, 1, mode="edge"), kernel, mode="valid")
                new[:n, d] = np.clip(dz[:n, d] + corr, -max_push, max_push)
                new[n:, d] = new[n - 1, d]
            if not grip_ok:
                grip_gain = min(grip_gain * 1.5, 3.0)
                new[:, 6] = (1 if want_grip == "close" else -1) * self.calib["grip_noise"] * grip_gain
            prev_mean_dz, prev_mean_got = mean_dz, mean_got
            dz = new
            actions = decode(z_base + dz)
        bgot = best["got"]
        info = dict(solve_iters=len(trace) - 1, solve_trace=trace, best_iter=best["it"],
                    final_err_max=float(np.abs(np.where(active, u - bgot.mean(0), 0)).max()),
                    row_rms=float(np.sqrt(((np.where(active[None], u[None] - bgot, 0)) ** 2).mean())),
                    final_score=best["score"][1], grip_ok=bool(best["grip_ok"]), grip_target=want_grip)
        return best["actions"], best["dz"], info

    def effective_scale(self, dz: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Push actually used / open-loop mapper push, per commanded axis (for online adaptation)."""
        s = np.full(6, np.nan)
        for d in range(6):
            if abs(u[d]) > 1e-6:
                base = self.noise_for_units(("+" if u[d] > 0 else "-") + AXES[d], abs(u[d]))
                if base > 1e-6:
                    s[d] = abs(dz[0, d]) / base
        return s

    def predicted_motion(self, actions: np.ndarray) -> dict:
        """Approximate hand motion (cm / deg) implied by env actions, using the same calibration."""
        out = {}
        for d, axis in enumerate(AXES):
            col = actions[:, d]
            pos = col.clip(min=0).sum() * self.calib["axes"]["+" + axis]["unit_per_step"]
            neg = col.clip(max=0).sum() * self.calib["axes"]["-" + axis]["unit_per_step"]
            out[axis] = float(pos + neg)
        return out

    def describe(self) -> str:
        lines = []
        for axis in AXES:
            p, n = self.calib["axes"]["+" + axis], self.calib["axes"]["-" + axis]
            unit = p["unit"]
            lines.append(f"{axis}: max offset speed about {self.max_units * min(p['unit_per_step'], n['unit_per_step']):.2f} "
                         f"{unit}/step")
        return "; ".join(lines)
