"""vlm_command-once (DESIGN_once.md): one Astra call per grasp, `command` + `start_step`, through the noise or as a residual. Start states, success rule
and noise strength as part G (run_grip.py); resumable (skips logged rows).

    launch experiments.gripper_commands.vlm_command.run_grip_once --out runs/gripper_commands/vlm_command/once/full --probe <direction_templates probe> \
        --suite libero_90 --task-ids 46,58 --episodes 12 --seed 110
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from rid.pi0_libero import Pi0LiberoBackend
from rid.probe import Simulator, execute_traj, policy_obs
from rid.mapper import NoiseMapper, calibrate
from experiments.planner_steering.vlm_planner.rollout import gripper_state, parse_args as rollout_args, scene_cm
from experiments.gripper_commands.scripted_command.run_grip import ALPHA, build_start, hand_cm
from experiments.gripper_commands.vlm_command import vlm as astra
from experiments.gripper_commands.vlm_command.run_grip import SEG, WINDOW, object_text

ARMS = ("pi0", "noise_now", "resid_now", "once_pos_noise", "once_pos_resid", "once_img_noise", "once_img_resid")
EXTRA = ("once_pos_resid_must", "resid_24")               # DESIGN_once_weak_confirm.md: no `none` offered; close from step 24, no VLM
HEIGHTS = (5.0, 10.0, 15.0)
SCHEMA = dict(type="object", additionalProperties=False, required=["command", "start_step", "reason"],
              properties=dict(command=dict(type="string", enum=["close", "open", "none"]), start_step=dict(type="integer"), reason=dict(type="string")))
SCHEMA_MUST = dict(SCHEMA, properties=dict(SCHEMA["properties"], command=dict(type="string", enum=["close", "open"])))
CHANNEL = dict(
    noise="HOW YOUR COMMAND ACTS: from `start_step` on, `close` shifts the policy's random input toward its own grasping behaviour. The policy then "
          "closes the fingers as part of its own grasp motion, which can include moving the hand first; it does not force the fingers shut at once, "
          "and the policy can still hold off. `open` shifts it toward its own releasing behaviour in the same way.",
    resid="HOW YOUR COMMAND ACTS: from `start_step` on, `close` sets the gripper command to closed, wherever the hand is at that moment; the fingers "
          "shut within a few steps. `open` opens them in the same way. The arm keeps following the policy.")


def prompt(name, grip, hand, obj, channel, info, must=False):
    t = [f"A Franka robot arm in a simulator is driven by a learned policy. The hand is above the {name}. GOAL: at step {WINDOW} the {name} must be "
         "lifted at least 3 cm above where it stands now and still be held in the hand.",
         "You only control the gripper. The policy moves the arm by itself (it may lower the hand, grasp and lift on its own, or hesitate).",
         f"YOU ARE ASKED ONLY ONCE, now, before the arm moves: one step is 50 ms, so all {WINDOW} steps take {WINDOW * .05:.1f} s, less than one of your answers.",
         f"Give a `command` ({'`close` or `open`' if must else '`close`, `open`, or `none` = leave the gripper to the policy'}) and a `start_step` from 0 to "
         f"{WINDOW - 1}: the step at which the command begins. It then stays in force until step {WINDOW}. Before `start_step` the policy controls the gripper."
         + ("" if must else " With `none`, `start_step` has no effect."),
         CHANNEL[channel], "", "NOW", f"- step 0 of {WINDOW}", f"- gripper: {grip}"]
    if info == "pos":
        t += [f"- hand (centre between the fingertips) at {astra.fmt(hand)} cm; +z is up",
              f"- {name} reference point (centre of its body) at {astra.fmt(obj)} cm",
              f"- hand minus object: dx {hand[0] - obj[0]:+.1f}, dy {hand[1] - obj[1]:+.1f}, dz {hand[2] - obj[2]:+.1f} cm"]
    t += ["", "Images: front camera, then the wrist camera (both as the policy sees them; the front image is mirrored left-right).",
          "Choose the command and its start step. Do not use any tools. Reply with the JSON only; `reason` in one short sentence."]
    return "\n".join(t)


def run(env, b, grip_noise, obs, arm, key, rng, language, calls_log, tag, vlm=(astra.MODEL, astra.EFFORT)):
    channel = None if arm == "pi0" else "noise" if "noise" in arm else "resid"
    decode = lambda ctx, z: b.to_env(b.denoise(ctx, z[None])[0], ctx.state)
    objs, _ = scene_cm(env)
    p0, hand0 = objs[key].copy(), hand_cm(obs)
    command, start, reply, failed = ("close", 0, None, 0) if arm.endswith("_now") else ("close", 24, None, 0) if arm == "resid_24" else ("none", 0, None, 0)
    must = arm.endswith("_must")
    if arm.startswith("once"):
        pobs = policy_obs(obs, language)
        text = prompt(object_text(key), gripper_state(obs, None)[0], hand0, p0, channel, arm.split("_")[1], must)
        try:
            reply = astra.ask(text, [pobs["observation/image"], pobs["observation/wrist_image"]], SCHEMA_MUST if must else SCHEMA, log=calls_log, tag=dict(tag, arm=arm, model=vlm[0]),
                              model=vlm[0], effort=vlm[1])
            command, start = reply["command"], int(np.clip(reply["start_step"], 0, WINDOW - 1))
        except RuntimeError as e:                       # logged; the policy keeps the gripper
            failed, reply = 1, dict(reason=str(e)[-300:])
    sign = dict(close=1.0, open=-1.0, none=0.0)[command]
    recs, t, last_grip, lifted, base0, start_hand = [], 0, None, 0.0, None, None
    while t < WINDOW:
        ctx = b.context(policy_obs(obs, language))
        z = b.sample_noise(rng)[0]
        if t == 0:
            base0 = decode(ctx, z)[:SEG].mean(0)        # the un-pushed first chunk: equal for every arm of a start
        row = max(0, start - t)                         # first row of this chunk at which the command is in force
        if sign and row < SEG and start_hand is None:
            start_hand = float(hand_cm(obs)[2] - scene_cm(env)[0][key][2])      # height at the start of that chunk
        if channel == "noise" and sign and row < len(z):
            z = z.copy()
            z[row:, 6] += sign * ALPHA * grip_noise
        a = decode(ctx, z).copy()
        if channel == "resid" and sign:
            a[row:, 6] = sign
        a = np.clip(a, -1, 1)
        obs, _, _ = execute_traj(env, a[:SEG], False)
        last_grip = float(a[SEG - 1, 6])
        t += SEG
        hand, obj = hand_cm(obs), scene_cm(env)[0][key]
        lifted = max(lifted, float(obj[2] - p0[2]))
        recs.append(dict(t=t - SEG, grip_action=float(a[:SEG, 6].mean()), typ=float((z[:, :7] ** 2).mean()), hand=hand.tolist(), obj=obj.tolist()))
    hand_obj = float(np.linalg.norm(obj - hand))
    return dict(success=bool(obj[2] - p0[2] >= 3.0 and hand_obj < 6.0), lifted_max=lifted, hand_obj=hand_obj, command=command, start_step=start,
                height_at_start=start_hand, reason=reply and reply.get("reason"), seconds=reply and reply.get("seconds"),
                tokens=reply and reply.get("tokens"), failed_calls=failed, closed_on_nothing=bool(last_grip > 0 and gripper_state(obs, last_grip)[1] < 0.005),
                typ=float(np.mean([r["typ"] for r in recs])), base0=base0.tolist(), chunks=recs)


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--heights", default=",".join(f"{h:g}" for h in HEIGHTS))
    p.add_argument("--vlm-model", default=astra.MODEL)               # DESIGN_once_weak.md: gpt-5.6-luna, low
    p.add_argument("--vlm-effort", default=astra.EFFORT)
    extra, rest = p.parse_known_args(sys.argv[1:] if argv is None else argv)
    args = rollout_args(rest + ["--planner", "none", "--steer", "noise"])
    args.arm_list = [x for x in extra.arms.split(",") if x]
    args.height_list = [float(x) for x in extra.heights.split(",") if x]
    args.vlm = (extra.vlm_model, extra.vlm_effort)
    return args


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    calib = calibrate(args.probe)
    b = Pi0LiberoBackend(args.checkpoint, args.batch, args.num_steps)
    grip_noise = NoiseMapper(calib, b.H, b.internal_dim, args.max_units, args.max_seg_steps).calib["grip_noise"]
    envs = {}
    try:
        for ep in range(args.episodes):                                 # seed-major: both tasks and every arm of a seed before the next seed
            for task in args.task_list:
                seed, tdir = args.seed + ep, out / f"{args.suite}_{task}"
                tdir.mkdir(exist_ok=True)
                log = tdir / "rows.jsonl"
                done = {(r["h"], r["seed"], r["arm"]) for r in map(json.loads, open(log))} if log.exists() else set()
                if all((h, seed, a) in done for h in args.height_list for a in args.arm_list):
                    continue
                if task not in envs:
                    args.task_id = task
                    envs[task] = Simulator(args, tdir)
                env = envs[task]
                for k, h in enumerate(args.height_list):
                    todo = [a for a in args.arm_list if (h, seed, a) not in done]
                    if not todo:
                        continue
                    env.call("episode", seed)
                    base = dict(task=task, seed=seed, h=h)
                    obs0, info = build_start(env, "A", h, 0.0, seed, k)
                    if obs0 is None:
                        with open(log, "a") as f:
                            f.writelines(json.dumps(dict(base, arm=a, setup_failed=info)) + "\n" for a in todo)
                        print(f"[vlm_command] task={task} seed={seed} h={h:g}: setup failed ({info})", flush=True)
                        continue
                    start_dz = float(hand_cm(obs0)[2] - scene_cm(env)[0][info["obj"]][2])
                    snap = env.call("snapshot")
                    for arm in todo:
                        env.call("restore", snap)
                        t0 = time.monotonic()
                        res = run(env, b, grip_noise, obs0, arm, info["obj"], np.random.default_rng(100000 * task + 1000 * seed + int(10 * h)),
                                  env.info["language"], tdir / "calls.jsonl", base, args.vlm)
                        with open(log, "a") as f:
                            f.write(json.dumps(dict(base, arm=arm, model=args.vlm[0] if arm.startswith("once") else None, obj=info["obj"], start_dz=start_dz, **res, elapsed_s=time.monotonic() - t0)) + "\n")
                        print(f"[vlm_command] task={task} seed={seed} h={h:g} {arm}: success={res['success']} {res['command']}@{res['start_step']} "
                              f"lifted={res['lifted_max']:.1f} {time.monotonic() - t0:.0f}s | {(res['reason'] or '')[:110]}", flush=True)
                    env.call("release", snap)
    finally:
        for e in envs.values():
            e.close()
    print("===== vlm_command once wrote", out, flush=True)


if __name__ == "__main__":
    main()
