"""vlm_planner stress test: does noise steering absorb PLANNER error better than direct action offsets?

No LLM. A geometric oracle plays the planner for pick-and-place tasks (object -> container, e.g.
libero_90 task 46): hover over the object, descend, close, lift, carry above the container, lower,
open. It re-plans every segment from simulator state like a P-controller and writes the same
command segments the LLM writes ("dx+..cm dy.. dz.. 8step grip=.."), i.e. offsets ON TOP of
pi0's own predicted motion.

Planner error: every grasp / place attempt draws a horizontal error vector of norm --errors cm
(random direction, seeded per episode, identical across arms) and the oracle aims at
object + error, as if the LLM misjudged where the object is. Height is not perturbed.

Arms (--arm):
  direct        actions = pi0 + offset                          (exact; the planner upper bound)
  noise         closed-loop noise solve (vlm_planner mapper)         (exact; ~= direct in the small-push regime)
  direct_soft   pick s in {0,.25,.5,.75,1}: pi0 + s*offset     (tolerance gating, action space)
  noise_select  pick among K pi0 noise samples x push strength (executed chunk is pure pi0 output)
Soft arms score each candidate by max(0, |predicted end - wanted end| - radius) + lam * s, so
inside --radius cm of what the planner wants, pi0 keeps control (the hypothesis: pi0's own
grasp behaviour then corrects the planner's error).

Metrics per episode: success, steps, grasp attempts, oracle decisions (phase starts = proxy for
LLM calls), grasp error = horizontal hand-object distance at the moment of closing (TRUE object),
container displacement.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from rid.pi0_libero import Pi0LiberoBackend
from rid.probe import Simulator, execute_traj, policy_obs
from rid.recording import _write_video
from rid.mapper import NoiseMapper, Segment, calibrate
from experiments.planner_steering.vlm_planner.rollout import Episode, parse_args as rollout_args, scene_cm

SEG = 8                 # steps per oracle segment
VMAX = 1.0              # wanted hand speed, cm/step per axis
HOVER, GRASP_DZ = 10.0, 1.0          # above object; hand - object z at grasp (from v3 logs: +0.5..1.4)
CARRY, RELEASE = 24.0, 16.0          # hand above container origin while carrying / when opening
XY_TOL, Z_TOL = 2.0, 1.5


def extra_args(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=("direct", "noise", "direct_soft", "noise_select", "direct_q", "noise_q"),
                   required=True, help="*_q: qualitative commands (direction + strength level, no cm)")
    p.add_argument("--errors", default="0,2,4",
                   help="planner error: position error norms (cm); for *_q arms direction error sigma (deg)")
    p.add_argument("--radius", type=float, default=2.0, help="soft arms: pi0 freedom radius (cm)")
    p.add_argument("--lam", type=float, default=0.5, help="soft arms: cost per unit push strength (cm)")
    p.add_argument("--k-samples", type=int, default=3, help="noise_select: pi0 noise samples per segment")
    p.add_argument("--max-attempts", type=int, default=3)
    return p.parse_known_args(argv)


class OracleEpisode(Episode):
    def __init__(self, env, backend, mapper, args, seed, err_cm):
        super().__init__(env, backend, mapper, None, args, seed)
        self.err_cm = err_cm
        self.err_rng = np.random.default_rng(10_000 * seed + int(round(err_cm * 10)))
        self.decisions = 0
        self.attempts = 0
        self.grasp_errors = []
        self.soft_s = []

    # ---------- geometry ----------
    def scene(self):
        objs, interest = scene_cm(self.env)
        return objs, interest[0], (interest[1] if len(interest) > 1 else None)

    def aabb(self, body):
        """World AABB (cm) of a body's collision geoms."""
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for g in self.env.call("geoms", [body]):
            if g["body"] != body or not g["collide"]:
                continue
            if g["type"] == 6:
                c = np.array([[a, b, d] for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)]) * g["size"]
                pts = g["pos"] + c @ g["mat"].T
            else:
                pts = np.stack([g["pos"] - g["rbound"], g["pos"] + g["rbound"]])
            lo, hi = np.minimum(lo, pts.min(0)), np.maximum(hi, pts.max(0))
        return lo * 100, hi * 100

    def joint(self, name):
        return self.env.call("scene")["joints"][name]

    def draw_error(self):
        a = self.err_rng.uniform(0, 2 * np.pi)
        return np.array([np.cos(a), np.sin(a), 0.0]) * self.err_cm

    # ---------- one segment toward a target ----------
    def wanted_offsets(self, hand, target, base, n):
        d = np.clip(target - hand, -VMAX * n, VMAX * n)
        pred = self.mapper.predicted_motion(base[:n])
        off = {}
        for i, a in enumerate(("x", "y", "z")):
            c = self.mapper.calib["axes"][("+" if d[i] - pred[a] >= 0 else "-") + a]
            lim = self.args.max_units * n * c["unit_per_step"] * 0.98
            off[a] = float(np.clip(d[i] - pred[a], -lim, lim))
        return d, off

    def candidates_cost(self, hand, goal, actions, s, n, want_grip):
        g = actions[:n, 6]
        if want_grip == "close" and g.min() <= 0 or want_grip == "open" and g.max() >= 0:
            return np.inf
        pm = self.mapper.predicted_motion(actions[:n])
        end = hand + np.array([pm["x"], pm["y"], pm["z"]])
        return max(0.0, float(np.linalg.norm(end - goal)) - self.args.radius) + self.args.lam * s

    def act(self, obs, target, grip, n=SEG):
        ctx, z_base, base = self.observe(obs)
        hand = np.asarray(obs["robot0_eef_pos"]) * 100
        d, off = self.wanted_offsets(hand, target, base, n)
        text = " ".join(f"d{a}{v:+.1f}cm" for a, v in off.items()) + f" {n}step grip={grip}"
        seg = Segment(text, n, off, grip)
        self.grip = grip
        arm = self.args.arm
        if arm in ("direct", "noise"):
            self.args.steer = arm
            actions, seg, info = self.steer(ctx, z_base, base, seg)
        else:
            seg, u, info = self.mapper.plan(seg)
            goal = hand + d
            best = None
            if arm == "direct_soft":
                for s in (0.0, 0.25, 0.5, 0.75, 1.0):
                    a = base.copy()
                    a[:, :6] = np.clip(a[:, :6] + s * u[None], -1, 1)
                    a[:, 6] = 1.0 if grip == "close" else -1.0
                    c = self.candidates_cost(hand, goal, a, s, n, grip)
                    if best is None or c < best[0]:
                        best = (c, a, s, 0)
            else:
                act_star, dz, sinfo = self.mapper.solve(
                    lambda z: self.decode(ctx, z), z_base, base, seg, u, n, scale=self.gain.copy(),
                    iters=self.args.refine, rows=True, grip=grip)
                info.update(sinfo)
                eff = self.mapper.effective_scale(dz, u)
                ok = np.isfinite(eff)
                self.gain[ok] = np.clip(0.5 * self.gain[ok] + 0.5 * eff[ok], 0.3, 3.0)
                move, gpush = dz.copy(), np.zeros_like(dz)
                move[:, 6], gpush[:, 6] = 0.0, dz[:, 6]
                zs = [z_base] + [self.backend.sample_noise(self.rng)[0] for _ in range(self.args.k_samples - 1)]
                for k, zk in enumerate(zs):
                    for s in (0.0, 0.5, 1.0):
                        a = act_star if (k == 0 and s == 1.0) else self.decode(ctx, zk + s * move + gpush)
                        c = self.candidates_cost(hand, goal, a, s, n, grip)
                        if best is None or c < best[0]:
                            best = (c, a, s, k)
                if not np.isfinite(best[0]):
                    best = (np.inf, act_star, 1.0, 0)
            actions = best[1]
            info.update(chosen_s=best[2], chosen_k=best[3], cost=float(best[0]))
            self.soft_s.append(best[2])
        n = min(n, self.args.max_t - self.t)
        obs, images, _ = execute_traj(self.env, actions[:n], True)
        self.frames.extend(images[::self.args.gif_stride])
        self.t += n
        self.last_grip = float(actions[n - 1, 6])
        hand1 = np.asarray(obs["robot0_eef_pos"]) * 100
        self.records.append(dict(t=self.t - n, target=target.tolist(), hand_before=hand.tolist(),
                                 hand_after=hand1.tolist(), command=text, grip=grip,
                                 chosen_s=info.get("chosen_s"), chosen_k=info.get("chosen_k")))
        return obs

    def go(self, obs, target_fn, grip, done_fn, max_segs=12):
        """Repeat segments toward target_fn() until done_fn() or stalled / out of segments."""
        self.decisions += 1
        stall = 0
        for _ in range(max_segs):
            if self.t >= self.args.max_t or self.success:
                break
            objs, o, c = self.scene()
            hand = np.asarray(obs["robot0_eef_pos"]) * 100
            target = target_fn(objs, o, c, hand)
            if done_fn(hand, target):
                break
            obs = self.act(obs, target, grip)
            self.success = bool(self.env.check_success())
            moved = np.linalg.norm(np.asarray(obs["robot0_eef_pos"]) * 100 - hand)
            stall = stall + 1 if moved < 0.7 else 0
            if stall >= 3:
                break
        return obs

    def hold(self, obs, grip, segs):
        self.decisions += 1
        for _ in range(segs):
            if self.t >= self.args.max_t or self.success:
                break
            hand = np.asarray(obs["robot0_eef_pos"]) * 100
            obs = self.act(obs, hand, grip, n=6)
            self.success = bool(self.env.check_success())
        return obs

    def run(self):
        lang = self.language
        if lang.startswith("close the") and "drawer" in lang:
            return self.run_contact(self.drawer_close_plan)
        if lang.startswith("close the microwave"):
            return self.run_contact(self.microwave_close_plan)
        if lang.startswith("turn on the stove"):
            return self.run_contact(self.stove_on_plan)
        return self.run_pick_place()

    # ---------- contact tasks: approach above, descend beside the part, push along a path ----------
    def run_contact(self, plan_fn):
        """plan_fn() -> dict(hover, contact, push=callable() -> next push target, z) using CURRENT
        simulator state (the oracle knows the true geometry; the planner error is added to every target)."""
        obs = self.env.call("episode", self.seed)
        self.success = False
        near_xy = lambda h, tg: np.linalg.norm((h - tg)[:2]) < XY_TOL and abs(h[2] - tg[2]) < Z_TOL
        near_z = lambda h, tg: abs(h[2] - tg[2]) < Z_TOL
        while self.t < self.args.max_t and not self.success and self.attempts < self.args.max_attempts:
            self.attempts += 1
            e = self.draw_error()
            plan = plan_fn()
            hand = np.asarray(obs["robot0_eef_pos"]) * 100
            if hand[2] < plan["hover"][2] - 3:                      # rise first, never sweep through parts
                obs = self.go(obs, lambda ob, o, c, h: np.array([h[0], h[1], plan["hover"][2]]), "close", near_z)
            obs = self.go(obs, lambda ob, o, c, h: plan_fn()["hover"] + e, "close", near_xy)
            obs = self.go(obs, lambda ob, o, c, h: plan_fn()["contact"] + e, "close", near_xy)
            hand = np.asarray(obs["robot0_eef_pos"]) * 100
            self.grasp_errors.append(float(np.linalg.norm((hand - plan_fn()["contact"])[:2])))
            obs = self.go(obs, lambda ob, o, c, h: plan_fn()["push"] + e, "close",
                          lambda h, tg: False, max_segs=14)
            if not self.success:                                    # back off upward, then retry
                obs = self.go(obs, lambda ob, o, c, h: h + [0, 0, 10], "close", near_z, max_segs=3)
        return dict(seed=self.seed, err_cm=self.err_cm, success=self.success, steps=self.t,
                    attempts=self.attempts, decisions=self.decisions, grasp_errors=self.grasp_errors,
                    container_moved_cm=0.0, obj_to_container_xy_cm=float("nan"),
                    soft_s_mean=float(np.mean(self.soft_s)) if self.soft_s else None,
                    segments=self.records)

    def drawer_close_plan(self):
        lang = self.language
        which = next(w for w in ("top", "middle", "bottom") if w in lang)
        cab = self.env.call("scene")["objects_of_interest"][0]
        j = self.joint(f"{cab}_{which}_level")
        o = -np.asarray(j["axis"])                                 # opening direction (drawer slides out)
        lo, hi = self.aabb(f"{cab}_cabinet_{which}")
        c, half = (lo + hi) / 2, (hi - lo) / 2
        front = c + o * abs(half @ o)
        z = lo[2] + 0.6 * (hi[2] - lo[2])
        contact = np.array([front[0], front[1], z]) + 4.0 * o
        return dict(hover=contact + [0, 0, hi[2] - z + 8], contact=contact,
                    push=np.array([front[0], front[1], z]) - 8.0 * o)

    def microwave_close_plan(self):
        mw = self.env.call("scene")["objects_of_interest"][0]
        name = next(k for k in self.env.call("scene")["joints"] if k.startswith(mw))
        j = self.joint(name)
        q, hinge = j["qpos"], np.asarray(j["anchor"]) * 100
        if not hasattr(self, "_door0"):                           # closed-door direction, once per episode
            lo, hi = self.aabb(j["body"])
            d = ((lo + hi) / 2 - hinge)[:2]
            d = d / np.linalg.norm(d)
            cq, sq = np.cos(-q), np.sin(-q)
            self._door0 = np.array([cq * d[0] - sq * d[1], sq * d[0] + cq * d[1]])
            self._door_r = 0.55 * 2 * np.linalg.norm(((lo + hi) / 2 - hinge)[:2])
            self._door_z = lo[2] + 0.5 * (hi[2] - lo[2])
        cq, sq = np.cos(q), np.sin(q)
        dirq = np.array([cq * self._door0[0] - sq * self._door0[1], sq * self._door0[0] + cq * self._door0[1]])
        m = np.array([-dirq[1], dirq[0]])                          # door point motion for increasing q (closing)
        p = hinge[:2] + self._door_r * dirq
        z = self._door_z
        contact = np.array([*(p - 7.0 * m), z])
        return dict(hover=contact + [0, 0, 16], contact=contact, push=np.array([*(p + 4.0 * m), z]))

    def stove_on_plan(self):
        st = self.env.call("scene")["objects_of_interest"][0]
        lo, hi = self.aabb(f"{st}_button")
        c, r = (lo + hi) / 2, 0.4 * (hi[0] - lo[0])
        z = lo[2] + 0.6 * (hi[2] - lo[2])
        # +z rotation turns it on: push the +y edge toward -x
        contact = np.array([c[0] + r + 4.0, c[1] + r, z])
        return dict(hover=contact + [0, 0, 10], contact=contact, push=np.array([c[0] - r - 4.0, c[1] + r, z]))

    def run_pick_place(self):
        obs = self.env.call("episode", self.seed)
        self.success = False
        objs0, o, c = self.scene()
        c0 = objs0[c].copy()
        near_xy = lambda h, tg: np.linalg.norm((h - tg)[:2]) < XY_TOL and abs(h[2] - tg[2]) < Z_TOL
        near_z = lambda h, tg: abs(h[2] - tg[2]) < Z_TOL
        while self.t < self.args.max_t and not self.success and self.attempts < self.args.max_attempts:
            self.attempts += 1
            e = self.draw_error()
            # 1. hover above the (believed) object, raising first if low
            obs = self.go(obs, lambda ob, o, c, h: ob[o] + e + [0, 0, HOVER], "open", near_xy)
            # 2. descend
            obs = self.go(obs, lambda ob, o, c, h: ob[o] + e + [0, 0, GRASP_DZ], "open", near_z)
            objs, _, _ = self.scene()
            hand = np.asarray(obs["robot0_eef_pos"]) * 100
            self.grasp_errors.append(float(np.linalg.norm((hand - objs[o])[:2])))
            obj_z0 = objs[o][2]
            # 3. close, 4. lift
            obs = self.hold(obs, "close", 2)
            obs = self.go(obs, lambda ob, o, c, h: np.array([h[0], h[1], ob[c][2] + CARRY]), "close", near_z)
            objs, _, _ = self.scene()
            hand = np.asarray(obs["robot0_eef_pos"]) * 100
            if objs[o][2] - obj_z0 < 4.0 or np.linalg.norm(objs[o] - hand) > 6.0:
                obs = self.hold(obs, "open", 1)       # missed: release and retry with a new estimate
                continue
            # 5. carry (stay high), 6. lower, 7. open
            e2 = self.draw_error()
            obs = self.go(obs, lambda ob, o, c, h: ob[c] + e2 + [0, 0, CARRY], "close", near_xy, max_segs=16)
            obs = self.go(obs, lambda ob, o, c, h: ob[c] + e2 + [0, 0, RELEASE], "close", near_z)
            obs = self.hold(obs, "open", 2)
            if not self.success:
                obs = self.go(obs, lambda ob, o, c, h: h + [0, 0, 8], "open", near_z, max_segs=3)
            if not self.success:
                objs, _, _ = self.scene()
                if np.linalg.norm(objs[o] - np.asarray(obs["robot0_eef_pos"]) * 100) > 6.0:
                    continue                           # dropped outside: try again
        objs, o, c = self.scene()
        return dict(seed=self.seed, err_cm=self.err_cm, success=self.success, steps=self.t,
                    attempts=self.attempts, decisions=self.decisions, grasp_errors=self.grasp_errors,
                    container_moved_cm=float(np.linalg.norm(objs[c] - c0)),
                    obj_to_container_xy_cm=float(np.linalg.norm((objs[o] - objs[c])[:2])),
                    soft_s_mean=float(np.mean(self.soft_s)) if self.soft_s else None,
                    segments=self.records)


LEVELS = {"slight": 0.2, "moderate": 0.4, "strong": 0.8}   # env-action units per step on top of pi0
ORDER = ("slight", "moderate", "strong")


class QualEpisode(OracleEpisode):
    """Qualitative planner: each command is a direction (one of 26 axis-sign combinations, like
    'left and down') plus a strength level (slight / moderate / strong) or 'stop', and it stays in
    force until the planner changes it. No centimetres anywhere. Executors, both one pi0 decode:
      direct_q  pi0 actions + LEVEL * direction                     (fixed action offset)
      noise_q   decode(z + calibrated push for LEVEL * direction)   (open loop, no solve)
    Planner error (deg): per phase a persistent direction bias ~ N(0, sigma) plus per-segment jitter
    N(0, sigma/2) in the horizontal plane, and with probability sigma/80 a strength level off by one.
    calls = number of times the command changed (proxy for LLM calls with event-triggered planning)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.calls, self.cmd, self.bias = 0, None, 0.0

    def draw_error(self):
        return np.zeros(3)

    def go(self, obs, target_fn, grip, done_fn, max_segs=12):
        self.bias = float(self.err_rng.normal(0, self.err_cm)) if self.err_cm else 0.0
        return super().go(obs, target_fn, grip, done_fn, max_segs)

    def command(self, v, grip):
        dist = float(np.linalg.norm(v))
        if dist < 1.0:
            return ((0, 0, 0), "stop", grip)
        a = np.radians(self.bias + (self.err_rng.normal(0, self.err_cm / 2) if self.err_cm else 0.0))
        v = np.array([v[0] * np.cos(a) - v[1] * np.sin(a), v[0] * np.sin(a) + v[1] * np.cos(a), v[2]])
        signs = tuple(int(np.sign(c)) if abs(c) > 0.38 * dist else 0 for c in v)
        lvl = 2 if dist > 8 else 1 if dist > 3 else 0
        if self.err_cm and self.err_rng.random() < min(0.5, self.err_cm / 80):
            lvl = int(np.clip(lvl + self.err_rng.choice((-1, 1)), 0, 2))
        return (signs, ORDER[lvl], grip)

    def act(self, obs, target, grip, n=SEG):
        ctx, z_base, base = self.observe(obs)
        hand = np.asarray(obs["robot0_eef_pos"]) * 100
        cmd = self.command(target - hand, grip)
        if cmd != self.cmd:
            self.calls += 1
            self.cmd = cmd
        signs, level, _ = cmd
        u = np.zeros(6)
        if level != "stop" and any(signs):
            dvec = np.array(signs, float)
            u[:3] = LEVELS[level] * dvec / np.linalg.norm(dvec)
        self.grip = grip
        if self.args.arm == "direct_q":
            actions = base.copy()
            actions[:, :6] = np.clip(actions[:, :6] + u[None], -1, 1)
            actions[:, 6] = 1.0 if grip == "close" else -1.0
        else:
            seg = Segment("q", n, {}, grip)
            dz = self.mapper.delta(seg, u)
            actions = self.decode(ctx, z_base + dz)
            g = actions[:n, 6]
            if grip == "close" and g.min() <= 0 or grip == "open" and g.max() >= 0:
                dz[:, 6] *= 2.0                       # gripper only: one stronger push
                actions = self.decode(ctx, z_base + dz)
        n = min(n, self.args.max_t - self.t)
        obs, images, _ = execute_traj(self.env, actions[:n], True)
        self.frames.extend(images[::self.args.gif_stride])
        self.t += n
        self.last_grip = float(actions[n - 1, 6])
        hand1 = np.asarray(obs["robot0_eef_pos"]) * 100
        self.records.append(dict(t=self.t - n, target=target.tolist(), hand_before=hand.tolist(),
                                 hand_after=hand1.tolist(), command=[list(signs), level, grip],
                                 offset=(actions[:n, :3] - base[:n, :3]).mean(0).tolist(), u=u[:3].tolist()))
        return obs

    def run(self):
        res = super().run()
        res["calls"] = self.calls
        return res


def summarize(out, meta, results):
    rows = []
    for err, eps in sorted(results.items()):
        ge = [g[0] for g in (e["grasp_errors"] for e in eps) if g]
        rows.append(dict(err_cm=err, n=len(eps), success=sum(e["success"] for e in eps),
                         steps=float(np.mean([e["steps"] for e in eps])),
                         attempts=float(np.mean([e["attempts"] for e in eps])),
                         decisions=float(np.mean([e["decisions"] for e in eps])),
                         calls=float(np.mean([e.get("calls", np.nan) for e in eps])),
                         first_grasp_err=float(np.median(ge)) if ge else float("nan"),
                         container_moved=float(np.median([e["container_moved_cm"] for e in eps])),
                         soft_s=float(np.mean([e["soft_s_mean"] for e in eps if e["soft_s_mean"] is not None]))
                         if any(e["soft_s_mean"] is not None for e in eps) else float("nan")))
    (out / "summary.json").write_text(json.dumps(dict(meta=meta, rows=rows), indent=2) + "\n")
    md = [f"# vlm_planner stress: arm={meta['arm']} task={meta['task']} radius={meta['radius']} lam={meta['lam']}", "",
          f"| planner error ({'deg' if meta['arm'].endswith('_q') else 'cm'}) | success | mean steps | grasp attempts | oracle decisions | command changes | "
          "first-grasp error median (cm) | container moved median (cm) | mean push strength |",
          "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        md.append(f"| {r['err_cm']:g} | {r['success']}/{r['n']} | {r['steps']:.0f} | {r['attempts']:.2f} | "
                  f"{r['decisions']:.1f} | {r['calls']:.1f} | {r['first_grasp_err']:.2f} | {r['container_moved']:.1f} | "
                  f"{r['soft_s']:.2f} |")
    md += ["", "First-grasp error = horizontal hand-to-object distance (true object) when closing on the "
           "first attempt; the injected planner error is the row's first column. Push strength: 1 = the "
           "planner's full offset, 0 = pi0 alone (soft arms only)."]
    (out / "summary.md").write_text("\n".join(md) + "\n")


def parse_args(argv=None):
    import sys
    extra, rest = extra_args(sys.argv[1:] if argv is None else argv)
    args = rollout_args(rest + ["--planner", "none", "--steer", "noise"])
    for k, v in vars(extra).items():
        setattr(args, k, v)
    return args


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise FileExistsError(f"Existing results in {out}; use a new --out")
    errors = [float(e) for e in args.errors.split(",")]
    calib = calibrate(args.probe)
    backend = Pi0LiberoBackend(args.checkpoint, args.batch, args.num_steps)
    mapper = NoiseMapper(calib, backend.H, backend.internal_dim, args.max_units, args.max_seg_steps)
    task = args.task_list[0]
    args.task_id = task
    tdir = out / f"{args.suite}_{task}"
    tdir.mkdir(exist_ok=True)
    meta = dict(arm=args.arm, task=task, radius=args.radius, lam=args.lam, args=vars(args))
    results = {}
    env = Simulator(args, tdir)
    try:
        obs = env.call("episode", args.seed)
        backend.check_sampler(backend.context(policy_obs(obs, env.info["language"])))
        for err in errors:
            results[err] = []
            for ep in range(args.episodes):
                seed = args.seed + ep
                t0 = time.monotonic()
                cls = QualEpisode if args.arm.endswith("_q") else OracleEpisode
                episode = cls(env, backend, mapper, args, seed, err)
                res = episode.run()
                res["elapsed_s"] = time.monotonic() - t0
                results[err].append(res)
                with open(tdir / "episodes.jsonl", "a") as f:
                    f.write(json.dumps(res, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
                if ep < 2:
                    _write_video(str(tdir / f"e{err:g}_ep{seed}_{'ok' if res['success'] else 'fail'}.gif"),
                                 [episode.frames], fps=10)
                print(f"[stress] arm={args.arm} err={err:g} seed={seed}: success={res['success']} "
                      f"steps={res['steps']} attempts={res['attempts']} grasp_err={res['grasp_errors']} "
                      f"{res['elapsed_s']:.0f}s", flush=True)
                summarize(out, meta, results)
    finally:
        env.close()
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
