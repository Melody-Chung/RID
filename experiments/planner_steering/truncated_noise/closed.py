"""truncated_noise S2/S3 (closed loop, LIBERO): one planner call per sub-goal (oracle target + error), then per chunk either
half-space truncated noise toward the target, a matched residual, a full residual controller, best of 4, or pi0 alone.
Gripper always pi0's own. Resumable: (task, arm, error, seed) already in episodes.jsonl are skipped.

    launch experiments.planner_steering.truncated_noise.closed --out runs/planner_steering/truncated_noise/closed --probe <direction_templates probe> \
        --calib runs/planner_steering/truncated_noise/calib/calib.json --task-ids 46,58 --episodes 10 --errors 0,3
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from rid.pi0_libero import Pi0LiberoBackend
from rid.probe import Simulator, execute_traj, policy_obs
from rid.recording import _write_video
from rid.mapper import NoiseMapper, calibrate
from experiments.planner_steering.vlm_planner.rollout import parse_args as rollout_args
from experiments.planner_steering.vlm_planner.stress import OracleEpisode
from experiments.planner_steering.truncated_noise.common import noise_dir, truncated, typ

ARMS = ("pi0", "trunc", "resid_matched", "resid_full", "best4")
SEG = 8
OBJ_DZ, CONT_DZ = 3.0, 16.0
ARRIVE = {"obj": (2.0, 2.5), "cont": (3.0, 4.0)}      # (horizontal, vertical) cm
RESUME_CM = 5.0
FREE_LIMIT = 48
MAX_CALLS = 6


class NudgeEpisode(OracleEpisode):
    def __init__(self, env, backend, mapper, args, seed, err_cm, arm):
        super().__init__(env, backend, mapper, args, seed, err_cm)
        self.arm = arm
        self.calls, self.steered, self.typs = 0, 0, []
        self.first_hold, self.hold_err = None, None

    def unit_offset(self, w, cm_per_8):
        """per-step env-action offset that moves the hand cm_per_8 cm along w over 8 steps (vlm_planner calibration)"""
        u = np.zeros(3)
        for d, a in enumerate("xyz"):
            ups = self.mapper.calib["axes"][("+" if w[d] >= 0 else "-") + a]["unit_per_step"]
            u[d] = w[d] * cm_per_8 / (SEG * ups)
        return u

    def act(self, obs, target):
        ctx = self.backend.context(policy_obs(obs, self.language))
        hand = np.asarray(obs["robot0_eef_pos"]) * 100
        n = min(SEG, self.args.max_t - self.t)
        b = self.backend
        if target is None or self.arm == "pi0":
            z = b.sample_noise(self.rng)[0]
            actions = self.decode(ctx, z)
        else:
            self.steered += n
            w = target - hand
            w = w / (np.linalg.norm(w) + 1e-9)
            if self.arm == "trunc":
                z = truncated(self.rng, noise_dir(self.mapper, w, b.H, b.internal_dim), self.args.c, 1)[0]
                actions = self.decode(ctx, z)
            elif self.arm == "best4":
                Z = b.sample_noise(self.rng, 4)
                A = [b.to_env(x, ctx.state) for x in b.denoise(ctx, Z)]
                prog = [np.dot([self.mapper.predicted_motion(a[:n])[k] for k in "xyz"], w) for a in A]
                j = int(np.argmax(prog))
                z, actions = Z[j], A[j]
            else:
                z = b.sample_noise(self.rng)[0]
                actions = self.decode(ctx, z).copy()
                if self.arm == "resid_matched":
                    actions[:, :3] += self.unit_offset(w, self.args.matched_cm)[None]
                else:                                           # resid_full: vlm_planner oracle P-controller on top of pi0
                    _, off = self.wanted_offsets(hand, target, actions, n)
                    for d, a in enumerate("xyz"):
                        ups = self.mapper.calib["axes"][("+" if off[a] >= 0 else "-") + a]["unit_per_step"]
                        actions[:, d] += np.clip(off[a] / (n * ups), -self.args.max_units, self.args.max_units)
                actions = np.clip(actions, -1, 1)
        self.typs.append(typ(z))
        obs, images, _ = execute_traj(self.env, actions[:n], True)
        if self.seed == self.args.seed:
            self.frames.extend(images[::self.args.gif_stride])
        self.t += n
        self.records.append(dict(t=self.t - n, hand=hand.tolist(), target=None if target is None else target.tolist(),
                                 steered=target is not None and self.arm != "pi0"))
        return obs

    def run(self):
        obs = self.env.call("episode", self.seed)
        objs, o, c = self.scene()
        c0, oz0 = objs[c].copy(), objs[o][2]
        phase, target, steering, free = "obj", None, True, 0
        planner = self.arm != "pi0"

        def new_target(ph, objs):
            self.calls += 1
            e = self.draw_error()
            return (objs[o] + e + [0, 0, OBJ_DZ]) if ph == "obj" else (objs[c] + e + [0, 0, CONT_DZ])

        if planner:
            target = new_target(phase, objs)
        self.success = False
        while self.t < self.args.max_t and not self.success:
            objs, _, _ = self.scene()
            hand = np.asarray(obs["robot0_eef_pos"]) * 100
            holding = np.linalg.norm(objs[o] - hand) < 6.0 and objs[o][2] - oz0 > 3.0
            if holding and self.first_hold is None:
                self.first_hold = self.t
                self.hold_err = float(np.linalg.norm((hand - objs[o])[:2]))
            if phase == "obj" and holding:
                phase, steering, free = "cont", True, 0
                if planner:
                    target = new_target(phase, objs) if self.calls < MAX_CALLS else target
            elif phase == "cont" and not holding and np.linalg.norm(objs[o] - hand) > 8.0:
                phase, steering, free = "obj", True, 0              # dropped
                if planner and self.calls < MAX_CALLS:
                    target = new_target(phase, objs)
            if planner and target is not None:
                dxy, dz = np.linalg.norm((hand - target)[:2]), abs(hand[2] - target[2])
                hx, hz = ARRIVE[phase]
                if steering and dxy < hx and dz < hz:
                    steering, free = False, 0
                elif not steering and np.linalg.norm(hand - target) > RESUME_CM:
                    steering = True
                if not steering:
                    free += SEG
                    if free > FREE_LIMIT and self.calls < MAX_CALLS:   # no grasp / release: ask again
                        target, steering, free = new_target(phase, objs), True, 0
            obs = self.act(obs, target if (planner and steering) else None)
            self.success = bool(self.env.check_success())
        objs, _, _ = self.scene()
        return dict(arm=self.arm, seed=self.seed, err_cm=self.err_cm, success=self.success, steps=self.t,
                    calls=self.calls, steered_steps=self.steered, first_hold=self.first_hold, hold_err=self.hold_err,
                    typ_mean=float(np.mean(self.typs)) if self.typs else None,
                    container_moved_cm=float(np.linalg.norm(objs[c] - c0)), segments=self.records)


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--errors", default="0,3")
    p.add_argument("--calib", required=True)
    p.add_argument("--c", type=float, default=None, help="truncation point (default: calib.json c_main)")
    extra, rest = p.parse_known_args(sys.argv[1:] if argv is None else argv)
    args = rollout_args(rest + ["--planner", "none", "--steer", "noise"])
    for k, v in vars(extra).items():
        setattr(args, k, v)
    cal = json.loads(Path(args.calib).read_text())
    args.c = args.c if args.c is not None else float(cal["c_main"])
    args.matched_cm = float(cal["matched_progress_cm_per_8_steps"])
    args.arm_list = [x for x in args.arms.split(",") if x]
    args.error_list = [float(e) for e in args.errors.split(",")]
    return args


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    calib = calibrate(args.probe)
    backend = Pi0LiberoBackend(args.checkpoint, args.batch, args.num_steps)
    mapper = NoiseMapper(calib, backend.H, backend.internal_dim, args.max_units, args.max_seg_steps)
    print(f"[truncated_noise] c={args.c} matched residual={args.matched_cm:.2f} cm / 8 steps arms={args.arm_list} "
          f"errors={args.error_list}", flush=True)
    for task in args.task_list:
        args.task_id = task
        tdir = out / f"{args.suite}_{task}"
        tdir.mkdir(exist_ok=True)
        done = set()
        if (tdir / "episodes.jsonl").exists():
            for line in open(tdir / "episodes.jsonl"):
                r = json.loads(line)
                done.add((r["arm"], float(r["err_cm"]), r["seed"]))
        env = Simulator(args, tdir)
        try:
            obs = env.call("episode", args.seed)
            backend.check_sampler(backend.context(policy_obs(obs, env.info["language"])))
            for ep in range(args.episodes):                   # seed-major: partial runs stay balanced across arms
                seed = args.seed + ep
                for err in args.error_list:
                    for arm in args.arm_list:
                        if (arm, err, seed) in done:
                            continue
                        t0 = time.monotonic()
                        e = NudgeEpisode(env, backend, mapper, args, seed, err, arm)
                        res = e.run()
                        res.update(task=task, elapsed_s=time.monotonic() - t0)
                        with open(tdir / "episodes.jsonl", "a") as f:
                            f.write(json.dumps(res, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
                        if e.frames:
                            _write_video(str(tdir / f"{arm}_e{err:g}_ep{seed}_{'ok' if res['success'] else 'fail'}.gif"),
                                         [e.frames], fps=10)
                        print(f"[truncated_noise] task={task} arm={arm} err={err:g} seed={seed}: success={res['success']} "
                              f"steps={res['steps']} calls={res['calls']} first_hold={res['first_hold']} "
                              f"steered={res['steered_steps']} typ={res['typ_mean']:.3f} {res['elapsed_s']:.0f}s", flush=True)
        finally:
            env.close()
    print("===== truncated_noise closed wrote", out, flush=True)


if __name__ == "__main__":
    main()
