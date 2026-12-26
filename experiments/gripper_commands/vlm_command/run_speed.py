"""vlm_command, part T (DESIGN.md): a speed-only command (factor k) from Astra against a deadline, through the noise (open-loop vlm_planner
mapper push for u = (k - 1) * pi0's mean motion), as the same offset added to the actions, or as the actions scaled by k.
Official LIBERO start states; resumable (skips logged rows).

    # calibration: pi0 alone, no deadline; writes deadline.json (0.6 x median steps of the successes, nearest multiple of 8)
    launch experiments.gripper_commands.vlm_command.run_speed --out runs/gripper_commands/vlm_command/calib --probe P --suite libero_object \
        --task-ids 0 --episodes 10 --seed 150 --arms pi0 --max-t 400 --calibrate
    launch experiments.gripper_commands.vlm_command.run_speed --out runs/gripper_commands/vlm_command/speed --probe P --suite libero_object --task-ids 0 \
        --episodes 30 --seed 100 --deadline-file runs/gripper_commands/vlm_command/calib/deadline.json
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
from rid.mapper import NoiseMapper, Segment, calibrate
from experiments.planner_steering.vlm_planner.rollout import gripper_state, parse_args as rollout_args, scene_cm
from experiments.gripper_commands.vlm_command import vlm as astra

ARMS = ("pi0", "noise_k2", "offset_k2", "scaled_k2", "astra_noise", "astra_offset", "astra_scaled")
SEG, ASK_EVERY, K_RANGE, K_FIXED = 8, 16, (0.5, 3.0), 2.0


class Runner:
    def __init__(self, env, backend, mapper, args, calls_log):
        self.env, self.b, self.mapper, self.args, self.calls_log = env, backend, mapper, args, calls_log

    def decode(self, ctx, z):
        return self.b.to_env(self.b.denoise(ctx, z[None])[0], ctx.state)

    def run(self, arm, seed, language, max_t, frames, tag):
        b, m = self.b, self.mapper
        channel = arm.split("_")[1] if arm.startswith("astra") else arm.split("_")[0]
        asks = arm.startswith("astra")
        k = K_FIXED if arm.endswith("_k2") else 1.0
        obs = self.env.call("episode", seed)
        rng = np.random.default_rng(seed)
        objs0, interest = scene_cm(self.env)
        target, container = interest[0], interest[1] if len(interest) > 1 else None
        t, success, last_grip, calls, failed = 0, False, None, 0, 0
        recs, history, imgs, seg_path = [], [], [], 0.0
        while t < max_t and not success:
            pobs = policy_obs(obs, language)
            ctx = b.context(pobs)
            z = b.sample_noise(rng)[0]
            base = self.decode(ctx, z)
            hand = np.asarray(obs["robot0_eef_pos"]) * 100
            reply = None
            if asks and t % ASK_EVERY == 0:
                objs, _ = scene_cm(self.env)
                grip_text, _ = gripper_state(obs, last_grip)
                nxt = m.predicted_motion(base[:SEG])
                moved = {n: (objs[n] - objs0[n]).tolist() for n in objs if n in objs0 and np.linalg.norm(objs[n] - objs0[n]) > 3.0}
                s = dict(instruction=language, deadline=max_t, t=t, k=k, gripper=grip_text, hand_cm=hand,
                         objects={n: objs[n] for n in (target, container) if n}, pi0_next=[nxt[a] for a in "xyz"], moved=moved,
                         history=history)
                try:
                    reply = astra.ask(astra.speed_prompt(s, channel), [pobs["observation/image"], pobs["observation/wrist_image"]],
                                      astra.T_SCHEMA, log=self.calls_log, tag=dict(tag, arm=arm, t=t))
                    calls += 1
                    k = float(np.clip(float(reply["k"]), *K_RANGE))
                except (RuntimeError, ValueError, TypeError) as e:
                    failed += 1
                    reply = dict(k=k, reason=f"(failed) {str(e)[-300:]}")
                print(f"[vlm_command] s{seed} {arm} t={t}: k={k:g} ({reply.get('seconds', 0):.0f}s) | {reply.get('reason', '')[:110]}", flush=True)
            vbar = base[:SEG, :3].mean(0)
            u = np.clip((k - 1.0) * vbar, -self.args.max_units, self.args.max_units)
            dz = None
            if channel == "pi0" or abs(k - 1.0) < 1e-9:
                actions = base.copy()
            elif channel == "noise":
                u6 = np.zeros(6)
                u6[:3] = u
                dz = m.delta(Segment("speed", SEG), u6)
                actions = self.decode(ctx, z + dz).copy()
            elif channel == "offset":
                actions = base.copy()
                actions[:, :3] += u
            elif channel == "scaled":
                actions = base.copy()
                actions[:, :3] *= k
            else:
                raise ValueError(arm)
            actions = np.clip(actions, -1, 1)
            zz = z if dz is None else z + dz
            n = min(SEG, max_t - t)
            obs, images, rows = execute_traj(self.env, actions[:n], frames)
            imgs.extend(images[::2])
            last_grip = float(actions[n - 1, 6])
            t += n
            success = bool(self.env.check_success())
            path = float(np.linalg.norm(np.diff(np.vstack([hand / 100, rows[:, :3]]), axis=0), axis=1).sum() * 100)
            seg_path += path
            off = (actions[:n, :3] - base[:n, :3]).mean(0)
            objs, _ = scene_cm(self.env)
            recs.append(dict(t=t - n, k=k, reply=reply, u=u.tolist(), vbar=vbar.tolist(), offset=off.tolist(),
                             offset_ratio=float(off @ u / (u @ u)) if u @ u > 1e-8 else None, path_cm=path,
                             pi0_path_pred=float(np.linalg.norm(base[:n, :3], axis=1).sum()), typ=float((zz[:, :7] ** 2).mean()),
                             typ_all=float((zz ** 2).mean()), hand_after=(np.asarray(obs["robot0_eef_pos"]) * 100).tolist(),
                             target_after=objs[target].tolist(), grip_action=float(actions[:n, 6].mean())))
            if asks and t % ASK_EVERY == 0:
                history.append(dict(t=t - ASK_EVERY, k=k, path=seg_path, gripper=gripper_state(obs, last_grip)[0]))
                seg_path = 0.0
        objs, _ = scene_cm(self.env)
        others = {n: float(np.linalg.norm(objs[n] - objs0[n])) for n in objs if n in objs0 and n not in (target, container)}
        lifted = max(r["target_after"][2] for r in recs) - objs0[target][2] if recs else 0.0
        res = dict(success=success, steps=t, calls=calls, failed_calls=failed, k_mean=float(np.mean([r["k"] for r in recs])),
                   path_cm=float(sum(r["path_cm"] for r in recs)), lifted_max=float(lifted),
                   target_container_xy=float(np.linalg.norm((objs[target] - objs[container])[:2])) if container else None,
                   others_moved_max=max(others.values()) if others else 0.0, others_moved_3cm=sum(v > 3.0 for v in others.values()),
                   container_moved=float(np.linalg.norm(objs[container] - objs0[container])) if container else None,
                   typ=float(np.mean([r["typ"] for r in recs])), chunks=recs)
        return res, imgs


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--calibrate", action="store_true", help="write deadline.json from these (pi0 alone) episodes")
    p.add_argument("--deadline-file", default="")
    extra, rest = p.parse_known_args(sys.argv[1:] if argv is None else argv)
    args = rollout_args(rest + ["--planner", "none", "--steer", "noise"])
    args.arm_list = [x for x in extra.arms.split(",") if x]
    args.calibrate, args.deadline_file = extra.calibrate, extra.deadline_file
    return args


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    max_t = args.max_t
    if args.deadline_file:
        max_t = int(json.loads(Path(args.deadline_file).read_text())["deadline"])
    calib = calibrate(args.probe)
    backend = Pi0LiberoBackend(args.checkpoint, args.batch, args.num_steps)
    mapper = NoiseMapper(calib, backend.H, backend.internal_dim, args.max_units, args.max_seg_steps)
    print(f"[vlm_command] arms={args.arm_list} horizon={max_t} model={astra.MODEL}/{astra.EFFORT}", flush=True)
    task = args.task_list[0]
    args.task_id = task
    tdir = out / f"{args.suite}_{task}"
    tdir.mkdir(exist_ok=True)
    log = tdir / "rows.jsonl"
    done = set()
    if log.exists():
        done = {(r["seed"], r["arm"]) for r in map(json.loads, open(log))}
    env = Simulator(args, tdir)
    try:
        language = env.info["language"]
        obs = env.call("episode", args.seed)
        ctx = backend.context(policy_obs(obs, language))
        z = backend.sample_noise(np.random.default_rng(0))[0]
        r = Runner(env, backend, mapper, args, None)
        checks = dict(determinism_max_abs=float(np.abs(r.decode(ctx, z) - r.decode(ctx, z)).max()), horizon=max_t)
        print(f"[vlm_command] determinism (same z twice): max |da| = {checks['determinism_max_abs']:.2e}", flush=True)
        (out / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
        for ep in range(args.episodes):                           # seed-major
            seed = args.seed + ep
            for arm in args.arm_list:
                if (seed, arm) in done:
                    continue
                t0 = time.monotonic()
                res, imgs = Runner(env, backend, mapper, args, tdir / "calls.jsonl").run(
                    arm, seed, language, max_t, seed == args.seed, dict(seed=seed))
                row = dict(seed=seed, arm=arm, horizon=max_t, **res, elapsed_s=time.monotonic() - t0)
                with open(log, "a") as f:
                    f.write(json.dumps(row) + "\n")
                if imgs:
                    _write_video(str(tdir / f"{arm}_s{seed}_{'ok' if res['success'] else 'fail'}.gif"), [imgs], fps=10)
                print(f"[vlm_command] seed={seed} {arm}: success={res['success']} steps={res['steps']} k_mean={res['k_mean']:.2f} "
                      f"path={res['path_cm']:.0f}cm calls={res['calls']} others_moved={res['others_moved_3cm']} "
                      f"typ={res['typ']:.2f} {row['elapsed_s']:.0f}s", flush=True)
    finally:
        env.close()
    if args.calibrate:
        rows = [json.loads(x) for x in open(log)]
        steps = sorted(r["steps"] for r in rows if r["arm"] == "pi0" and r["success"])
        if len(steps) < 5:
            raise SystemExit(f"calibration: only {len(steps)} pi0 successes; cannot set a deadline")
        med = float(np.median(steps))
        dl = int(8 * round(0.6 * med / 8))
        (out / "deadline.json").write_text(json.dumps(dict(deadline=dl, median_steps=med, steps=steps, n=len(rows))) + "\n")
        print(f"[vlm_command] calibration: pi0 median {med:.0f} steps over {len(steps)}/{len(rows)} successes -> deadline {dl}", flush=True)
    print("===== vlm_command speed wrote", out, flush=True)


if __name__ == "__main__":
    main()
