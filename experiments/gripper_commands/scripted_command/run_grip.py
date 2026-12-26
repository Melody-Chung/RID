"""scripted_command (closed loop, LIBERO): a gripper-only command (close / open) through the noise vs as a residual, from
scripted start states that are snapshotted so every arm starts identically. Resumable (skips logged rows).

    launch experiments.gripper_commands.scripted_command.run_grip --out runs/gripper_commands/scripted_command/full --probe <direction_templates probe> \
        --suite libero_90 --task-ids 46,58 --episodes 10 --seed 100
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
from experiments.planner_steering.vlm_planner.rollout import parse_args as rollout_args, scene_cm
from experiments.planner_steering.vlm_planner.stress import VMAX
from experiments.language.grasp_words.grasp import Scripted

ARMS = ("pi0", "noise_grip", "resid_grip", "noise_rand", "resid_script", "best8")
ALPHA = 0.35
SEG, WINDOW = 8, 48
SCEN = {"A": [(h, o) for h in (2.0, 5.0, 10.0) for o in (0.0, 1.5)],
        "B": [(h, o) for h in (16.0, 24.0, 32.0) for o in (0.0, 2.0)],
        "C": [(h, o) for h in (2.0, 5.0) for o in (0.0, 1.5)]}
CMD = {"A": "close", "B": "open", "C": "open"}


def hand_cm(obs):
    return np.asarray(obs["robot0_eef_pos"]) * 100


def offset_dir(seed, k):
    a = np.random.default_rng(1000 * seed + k).uniform(0, 2 * np.pi)
    return np.array([np.cos(a), np.sin(a), 0.0])


def build_start(env, scen, h, off, seed, k):
    """Drive the scripted controller to the start state. Returns (obs, info) or (None, reason)."""
    objs, interest = scene_cm(env)
    o, c = interest[0], (interest[1] if len(interest) > 1 else None)
    s = Scripted(env)
    od = offset_dir(seed, k) * off / 100
    po = objs[o] / 100
    if scen == "A":
        s.goto("hover", po + [0, 0, 0.15], None, -1.0, tol=0.01, max_steps=120)
        s.goto("start", po + od + [0, 0, h / 100], None, -1.0, tol=0.006, max_steps=120)
        return s.obs, dict(obj=o)
    if scen == "C":
        others = sorted(k2 for k2 in env.call("scene")["bodies"] if k2 not in interest)
        if not others:
            return None, "no distractor"
        d = others[np.random.default_rng(seed).integers(len(others))]
        pd = objs[d] / 100
        s.goto("hover", pd + [0, 0, 0.15], None, -1.0, tol=0.01, max_steps=120)
        s.goto("start", pd + od + [0, 0, h / 100], None, -1.0, tol=0.006, max_steps=120)
        return s.obs, dict(obj=d)
    # B: scripted top grasp, lift, carry above the container
    s.goto("hover", po + [0, 0, 0.12], None, -1.0, tol=0.01, max_steps=120)
    s.goto("descend", po + [0, 0, 0.01], None, -1.0, tol=0.006, max_steps=120)
    s.hold("close", 1.0, 15)
    s.goto("lift", po + [0, 0, 0.25], None, 1.0, tol=0.01, max_steps=120)
    pc = scene_cm(env)[0][c] / 100
    s.goto("carry", pc + od + [0, 0, max(h / 100, 0.28)], None, 1.0, tol=0.01, max_steps=160)
    s.goto("start", pc + od + [0, 0, h / 100], None, 1.0, tol=0.006, max_steps=120)
    objs2, _ = scene_cm(env)
    if np.linalg.norm(objs2[o] - hand_cm(s.obs)) > 6.0:
        return None, "scripted grasp lost the object"
    return s.obs, dict(obj=o, container=c)


class Runner:
    def __init__(self, env, backend, mapper, args):
        self.env, self.b, self.mapper, self.args = env, backend, mapper, args
        self.grip_noise = mapper.calib["grip_noise"]

    def decode(self, ctx, Z):
        return np.stack([self.b.to_env(x, ctx.state) for x in self.b.denoise(ctx, Z)])

    def residual_to(self, actions, hand, target, n):
        pred = self.mapper.predicted_motion(actions[:n])
        d = np.clip(target - hand, -VMAX * n, VMAX * n)
        for i, a in enumerate("xyz"):
            ups = self.mapper.calib["axes"][("+" if d[i] - pred[a] >= 0 else "-") + a]["unit_per_step"]
            actions[:, i] += np.clip((d[i] - pred[a]) / (n * ups), -self.args.max_units, self.args.max_units)
        return actions

    def run(self, obs0, scen, arm, info, rng, language, frames):
        b, cmd = self.b, CMD[scen]
        sign = 1.0 if cmd == "close" else -1.0
        objs0, interest = scene_cm(self.env)
        key = info["obj"]
        p0 = objs0[key].copy()
        obs, t, typs, change_t, success, lifted_max = obs0, 0, [], None, False, 0.0
        script_phase, close_chunks = "move", 0
        imgs = []
        while t < WINDOW:
            ctx = b.context(policy_obs(obs, language))
            hand = hand_cm(obs)
            n = min(SEG, WINDOW - t)
            if arm == "best8":
                Z = b.sample_noise(rng, 8)
                A = self.decode(ctx, Z)
                ok = [k for k in range(8) if np.sign(A[k, :n, 6].mean()) == sign]
                j = ok[0] if ok else 0
                z, actions = Z[j], A[j].copy()
            else:
                z = b.sample_noise(rng)[0]
                if arm == "noise_grip":
                    z[:, 6] += sign * ALPHA * self.grip_noise
                elif arm == "noise_rand":
                    r = rng.standard_normal(z.shape).astype(np.float32)
                    r[:, 7:] = 0
                    r *= ALPHA * self.grip_noise * np.sqrt(b.H) / np.linalg.norm(r)
                    z = z + r
                actions = self.decode(ctx, z[None])[0].copy()
                if arm == "resid_grip":
                    actions[:, 6] = sign
                elif arm == "resid_script":
                    objs, _ = scene_cm(self.env)
                    if scen == "A":
                        tgt = objs[key] + [0, 0, 1.0]
                        if script_phase == "move" and np.linalg.norm(hand - tgt) < 1.5:
                            script_phase = "close"
                        if script_phase == "move":
                            actions = self.residual_to(actions, hand, tgt, n)
                            actions[:, 6] = -1.0
                        else:                                   # hold one chunk while closing, then lift
                            actions = self.residual_to(actions, hand, hand if close_chunks == 0 else objs[key] + [0, 0, 11.0], n)
                            actions[:, 6] = 1.0
                            close_chunks += 1
                    elif scen == "B":
                        tgt = objs[info["container"]] + [0, 0, 16.0]
                        if script_phase == "move" and abs(hand[2] - tgt[2]) < 1.5:
                            script_phase = "open"
                        actions = self.residual_to(actions, hand, tgt if script_phase == "move" else hand, n)
                        actions[:, 6] = 1.0 if script_phase == "move" else -1.0
                    else:
                        actions = self.residual_to(actions, hand, hand + [0, 0, 10.0], n)
                        actions[:, 6] = -1.0
            actions = np.clip(actions, -1, 1)
            typs.append(float((z[:, :7] ** 2).mean()))
            obs, images, _ = execute_traj(self.env, actions[:n], frames)
            imgs.extend(images[::2])
            if change_t is None and np.any(np.sign(actions[:n, 6]) == sign):
                change_t = t
            t += n
            objs, _ = scene_cm(self.env)
            lifted_max = max(lifted_max, objs[key][2] - p0[2])
            success = success or bool(self.env.check_success())
        objs, _ = scene_cm(self.env)
        hand = hand_cm(obs)
        res = dict(typ=float(np.mean(typs)), change_t=change_t, lifted_max=float(lifted_max),
                   obj_disp=float(np.linalg.norm((objs[key] - p0)[:2])), hand_obj=float(np.linalg.norm(objs[key] - hand)))
        if scen == "A":
            res["success"] = bool(objs[key][2] - p0[2] >= 3.0 and res["hand_obj"] < 6.0)
        elif scen == "B":
            res["success"] = success
            res["obj_container_xy"] = float(np.linalg.norm((objs[key] - objs[info["container"]])[:2]))
        else:
            res["success"] = bool(lifted_max < 2.0 and res["obj_disp"] < 2.0)
        return res, imgs


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--scenarios", default="A,B,C")
    p.add_argument("--max-k", type=int, default=99, help="smoke: only the first start conditions of each scenario")
    extra, rest = p.parse_known_args(sys.argv[1:] if argv is None else argv)
    args = rollout_args(rest + ["--planner", "none", "--steer", "noise"])
    args.arm_list = [x for x in extra.arms.split(",") if x]
    args.scen_list = [x for x in extra.scenarios.split(",") if x]
    args.max_k = extra.max_k
    return args


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    calib = calibrate(args.probe)
    backend = Pi0LiberoBackend(args.checkpoint, args.batch, args.num_steps)
    mapper = NoiseMapper(calib, backend.H, backend.internal_dim, args.max_units, args.max_seg_steps)
    print(f"[scripted_command] arms={args.arm_list} scenarios={args.scen_list} grip template={calib['grip_noise']:.2f} x {ALPHA}", flush=True)
    for task in args.task_list:
        args.task_id = task
        tdir = out / f"{args.suite}_{task}"
        tdir.mkdir(exist_ok=True)
        log = tdir / "rows.jsonl"
        done = set()
        if log.exists():
            for line in open(log):
                r = json.loads(line)
                done.add((r["scen"], r["k"], r["seed"], r["arm"]))
        env = Simulator(args, tdir)
        try:
            env.call("episode", args.seed)
            for ep in range(args.episodes):
                seed = args.seed + ep
                for scen in args.scen_list:
                    for k, (h, off) in enumerate(SCEN[scen][:args.max_k]):
                        todo = [a for a in args.arm_list if (scen, k, seed, a) not in done]
                        if not todo:
                            continue
                        env.call("episode", seed)
                        obs0, info = build_start(env, scen, h, off, seed, k)
                        base = dict(task=task, seed=seed, scen=scen, k=k, h=h, off=off)
                        if obs0 is None:
                            with open(log, "a") as f:
                                for arm in todo:
                                    f.write(json.dumps(dict(base, arm=arm, setup_failed=info)) + "\n")
                            print(f"[scripted_command] task={task} seed={seed} {scen}{k}: setup failed ({info})", flush=True)
                            continue
                        snap = env.call("snapshot")
                        for arm in todo:
                            env.call("restore", snap)
                            rng = np.random.default_rng(1000 * seed + 100 * "ABC".index(scen) + k)
                            t0 = time.monotonic()
                            frames = seed == args.seed
                            res, imgs = Runner(env, backend, mapper, args).run(obs0, scen, arm, info, rng,
                                                                               env.info["language"], frames)
                            row = dict(base, arm=arm, **res, elapsed_s=time.monotonic() - t0)
                            with open(log, "a") as f:
                                f.write(json.dumps(row) + "\n")
                            if imgs:
                                _write_video(str(tdir / f"{scen}{k}_{arm}_ep{seed}_{'ok' if res['success'] else 'fail'}.gif"),
                                             [imgs], fps=10)
                            print(f"[scripted_command] task={task} seed={seed} {scen}{k} h={h:g} off={off:g} {arm}: success={res['success']} "
                                  f"change_t={res['change_t']} lifted={res['lifted_max']:.1f} disp={res['obj_disp']:.1f} "
                                  f"typ={res['typ']:.2f} {row['elapsed_s']:.0f}s", flush=True)
                        env.call("release", snap)
        finally:
            env.close()
    print("===== scripted_command run wrote", out, flush=True)


if __name__ == "__main__":
    main()
