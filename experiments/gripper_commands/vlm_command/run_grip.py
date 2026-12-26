"""vlm_command, part G (DESIGN.md): a gripper-only command from Astra, through the noise or as a residual. scripted_command scenario A start
states (hand above the task object, gripper open), snapshotted so every arm starts identically; resumable (skips logged rows).

    launch experiments.gripper_commands.vlm_command.run_grip --out runs/gripper_commands/vlm_command/grip --probe <direction_templates probe> \
        --suite libero_90 --task-ids 46,58 --episodes 8 --seed 100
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
from experiments.planner_steering.vlm_planner.rollout import gripper_state, parse_args as rollout_args, scene_cm
from experiments.gripper_commands.scripted_command.run_grip import ALPHA, build_start, hand_cm
from experiments.gripper_commands.vlm_command import vlm as astra

ARMS = ("pi0", "noise_now", "resid_now", "astra_pos_noise", "astra_pos_resid", "astra_img_noise", "astra_img_resid")
HEIGHTS = (2.0, 5.0, 10.0, 15.0)
SEG, WINDOW = 8, 64


NAMES = {"alphabet_soup": "alphabet soup can", "ketchup": "ketchup bottle"}


def object_text(key):
    stem = "_".join(p for p in key.split("_") if not p.isdigit())
    return NAMES.get(stem, stem.replace("_", " "))


class Runner:
    def __init__(self, env, backend, mapper, args, calls_log):
        self.env, self.b, self.args, self.calls_log = env, backend, args, calls_log
        self.grip_noise = mapper.calib["grip_noise"]

    def decode(self, ctx, z):
        return self.b.to_env(self.b.denoise(ctx, z[None])[0], ctx.state)

    def run(self, obs0, arm, info, rng, language, frames, tag):
        b, key = self.b, info["obj"]
        channel = "noise" if arm.endswith("noise") else "resid" if arm.endswith("resid") else None
        asks = arm.startswith("astra")
        level = arm.split("_")[1] if asks else None
        latched = "close" if arm.endswith("_now") else None
        if arm == "noise_now":
            channel = "noise"
        elif arm == "resid_now":
            channel = "resid"
        objs0, _ = scene_cm(self.env)
        p0 = objs0[key].copy()
        obs, t, last_grip, done_asking = obs0, 0, None, False
        recs, history, imgs, first_close = [], [], [], None
        lifted_max, calls, failed, base0 = 0.0, 0, 0, None
        while t < WINDOW:
            pobs = policy_obs(obs, language)
            ctx = b.context(pobs)
            hand = hand_cm(obs)
            objs, _ = scene_cm(self.env)
            grip_text, width = gripper_state(obs, last_grip)
            reply = None
            if asks and not done_asking:
                s = dict(object_text=object_text(key), window=WINDOW, t=t, gripper=grip_text, latched=latched, history=history,
                         hand_cm=hand, object_cm=objs[key])
                text = astra.grip_prompt(s, "noise" if channel == "noise" else "residual", level)
                try:
                    reply = astra.ask(text, [pobs["observation/image"], pobs["observation/wrist_image"]], astra.G_SCHEMA,
                                      log=self.calls_log, tag=dict(tag, arm=arm, t=t))
                    calls += 1
                    latched = None if reply["command"] == "none" else reply["command"]
                    if reply["command"] == "close" and first_close is None:
                        first_close = dict(t=t, dz=float(hand[2] - objs[key][2]), dxy=float(np.linalg.norm((hand - objs[key])[:2])))
                except RuntimeError as e:
                    failed += 1
                    reply = dict(command="(failed)", reason=str(e)[-300:])
                print(f"[vlm_command] {tag['task']} s{tag['seed']} h{tag['h']:g} {arm} t={t}: {reply['command']} "
                      f"({reply.get('seconds', 0):.0f}s) dz={hand[2] - objs[key][2]:+.1f} | {reply.get('reason', '')[:110]}", flush=True)
            z = b.sample_noise(rng)[0]
            if t == 0:
                base0 = self.decode(ctx, z)[:SEG].mean(0)       # the un-pushed first chunk: equal for every arm of a start
            sign = 0.0 if latched is None else (1.0 if latched == "close" else -1.0)
            if channel == "noise" and sign:
                z = z.copy()
                z[:, 6] += sign * ALPHA * self.grip_noise
            actions = self.decode(ctx, z).copy()
            if channel == "resid" and sign:
                actions[:, 6] = sign
            actions = np.clip(actions, -1, 1)
            n = min(SEG, WINDOW - t)
            obs, images, _ = execute_traj(self.env, actions[:n], frames)
            imgs.extend(images[::2])
            last_grip = float(actions[n - 1, 6])
            t += n
            hand1 = hand_cm(obs)
            objs, _ = scene_cm(self.env)
            lift = float(objs[key][2] - p0[2])
            lifted_max = max(lifted_max, lift)
            held = lift >= 3.0 and float(np.linalg.norm(objs[key] - hand1)) < 6.0
            grip_after, _ = gripper_state(obs, last_grip)
            recs.append(dict(t=t - n, command=reply["command"] if reply else None, reason=reply.get("reason") if reply else None,
                             seconds=reply.get("seconds") if reply else None, tokens=reply.get("tokens") if reply else None,
                             latched=latched, grip_action=float(actions[:n, 6].mean()), typ=float((z[:, :7] ** 2).mean()),
                             hand=hand.tolist(), hand_after=hand1.tolist(), obj_after=objs[key].tolist(), lift=lift, held=held))
            history.append(dict(t=t - n, command=reply["command"] if reply else (latched or "none"),
                                moved=(hand1 - hand).tolist(), gripper=grip_after))
            if held and asks:
                done_asking = True
        objs, _ = scene_cm(self.env)
        hand = hand_cm(obs)
        hand_obj = float(np.linalg.norm(objs[key] - hand))
        _, width = gripper_state(obs, last_grip)
        res = dict(success=bool(objs[key][2] - p0[2] >= 3.0 and hand_obj < 6.0), lifted_max=float(lifted_max),
                   obj_disp=float(np.linalg.norm((objs[key] - p0)[:2])), hand_obj=hand_obj, calls=calls, failed_calls=failed,
                   first_close=first_close, closed_on_nothing=bool(last_grip > 0 and width < 0.005),
                   typ=float(np.mean([r["typ"] for r in recs])), base0=base0.tolist(), chunks=recs)
        return res, imgs


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--heights", default=",".join(f"{h:g}" for h in HEIGHTS))
    extra, rest = p.parse_known_args(sys.argv[1:] if argv is None else argv)
    args = rollout_args(rest + ["--planner", "none", "--steer", "noise"])
    args.arm_list = [x for x in extra.arms.split(",") if x]
    args.height_list = [float(x) for x in extra.heights.split(",") if x]
    return args


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    calib = calibrate(args.probe)
    backend = Pi0LiberoBackend(args.checkpoint, args.batch, args.num_steps)
    mapper = NoiseMapper(calib, backend.H, backend.internal_dim, args.max_units, args.max_seg_steps)
    print(f"[vlm_command] arms={args.arm_list} heights={args.height_list} model={astra.MODEL}/{astra.EFFORT} "
          f"grip push={ALPHA} x {calib['grip_noise']:.2f}", flush=True)
    checks = {}
    for task in args.task_list:
        args.task_id = task
        tdir = out / f"{args.suite}_{task}"
        tdir.mkdir(exist_ok=True)
        log = tdir / "rows.jsonl"
        done = set()
        if log.exists():
            for line in open(log):
                r = json.loads(line)
                done.add((r["h"], r["seed"], r["arm"]))
        env = Simulator(args, tdir)
        try:
            obs = env.call("episode", args.seed)
            ctx = backend.context(policy_obs(obs, env.info["language"]))
            z = backend.sample_noise(np.random.default_rng(0))[0]
            r = Runner(env, backend, mapper, args, None)
            checks[task] = dict(determinism_max_abs=float(np.abs(r.decode(ctx, z) - r.decode(ctx, z)).max()))
            print(f"[vlm_command] determinism (same z twice): max |da| = {checks[task]['determinism_max_abs']:.2e}", flush=True)
            for ep in range(args.episodes):                       # seed-major: every arm of a start before the next start
                seed = args.seed + ep
                for k, h in enumerate(args.height_list):
                    todo = [a for a in args.arm_list if (h, seed, a) not in done]
                    if not todo:
                        continue
                    env.call("episode", seed)
                    obs0, info = build_start(env, "A", h, 0.0, seed, k)
                    base = dict(task=task, seed=seed, h=h)
                    if obs0 is None:
                        with open(log, "a") as f:
                            for arm in todo:
                                f.write(json.dumps(dict(base, arm=arm, setup_failed=info)) + "\n")
                        print(f"[vlm_command] task={task} seed={seed} h={h:g}: setup failed ({info})", flush=True)
                        continue
                    start_dz = float(hand_cm(obs0)[2] - scene_cm(env)[0][info["obj"]][2])
                    snap = env.call("snapshot")
                    for arm in todo:
                        env.call("restore", snap)
                        rng = np.random.default_rng(100000 * task + 1000 * seed + int(10 * h))
                        t0 = time.monotonic()
                        frames = seed == args.seed
                        res, imgs = Runner(env, backend, mapper, args, tdir / "calls.jsonl").run(
                            obs0, arm, info, rng, env.info["language"], frames, base)
                        row = dict(base, arm=arm, obj=info["obj"], start_dz=start_dz, **res, elapsed_s=time.monotonic() - t0)
                        with open(log, "a") as f:
                            f.write(json.dumps(row) + "\n")
                        if imgs:
                            _write_video(str(tdir / f"h{h:g}_{arm}_s{seed}_{'ok' if res['success'] else 'fail'}.gif"), [imgs], fps=10)
                        print(f"[vlm_command] task={task} seed={seed} h={h:g} {arm}: success={res['success']} lifted={res['lifted_max']:.1f} "
                              f"calls={res['calls']} first_close={res['first_close']} typ={res['typ']:.2f} {row['elapsed_s']:.0f}s",
                              flush=True)
                    env.call("release", snap)
        finally:
            env.close()
    (out / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    print("===== vlm_command grip wrote", out, flush=True)


if __name__ == "__main__":
    main()
