"""template_transfer (closed loop): closed-loop steered rollouts. What does pi0 do when the SAME delta noise is added at
every re-plan for a whole episode? Drift smoothly, stall at an offset, or move in steps?

For each episode seed and steering direction, separate full rollouts from the same initial state:
  baseline   unmodified pi0
  direct     pi0's chunk + alpha * v on every row (action-space reference)
  transfer   z = z_base + template[dir, alpha]   (frozen mean dz from the source probe)
  naive      z = z_base + push on noise dims 0-6 along v (template's norm on those dims)
Every re-plan executes K steps (default 10, as the templates' probe), with no inversion.
Steering is active for t in [steer_from, steer_until); outside that window pi0 runs unmodified,
so release / recovery can be watched as well.
Outputs per (episode, direction): one side-by-side GIF (baseline | direct | transfer | naive),
plus rollouts.npz (per-step end-effector trajectories, success) for analyze_rollout.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from rid.action_execution import ACTION_EXECUTION
from rid.directions import edit_env_chunk
from rid.noise_transfer import fit_templates, naive_delta
from rid.pi0_libero import Pi0LiberoBackend
from rid.probe import Simulator, execute_traj, policy_obs
from rid.recording import _write_video

ARMS = ("baseline", "direct", "transfer", "naive")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sim-python", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--source", required=True, help="probe.npz with the direction templates (direction_templates)")
    p.add_argument("--method", default="inv:flowdagger")
    p.add_argument("--suite", default="libero_90")
    p.add_argument("--task-id", type=int, default=46)
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--seed", type=int, default=100, help="episode seeds seed..seed+episodes-1")
    p.add_argument("--directions", default="+y,-y")
    p.add_argument("--alpha", type=float, default=0.25)
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--exec-steps", type=int, default=10)
    p.add_argument("--max-t", type=int, default=300)
    p.add_argument("--steer-from", type=int, default=0)
    p.add_argument("--steer-until", type=int, default=10 ** 6)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--num-steps", type=int, default=10)
    p.add_argument("--gif-stride", type=int, default=2, help="keep every n-th frame in the GIFs")
    args = p.parse_args(argv)
    args.direction_list = [d for d in args.directions.split(",") if d]
    args.arm_list = [a for a in args.arms.split(",") if a]
    unknown = set(args.arm_list) - set(ARMS)
    if unknown:
        p.error(f"unknown arms {sorted(unknown)}; choose from {ARMS}")
    if args.exec_steps < 1 or args.max_t < 1 or args.episodes < 1 or args.alpha <= 0:
        p.error("exec-steps, max-t, episodes and alpha must be positive")
    return args


def chunk_actions(arm, backend, ctx, z_base, base_actions, direction, alpha, template, steering):
    if arm == "baseline" or not steering:
        return base_actions
    if arm == "direct":
        return edit_env_chunk(base_actions, direction, alpha, "offset")[0]
    delta = template if arm == "transfer" else naive_delta(template, direction)
    return backend.to_env(backend.denoise(ctx, (z_base + delta)[None])[0], ctx.state)


def rollout(env, backend, args, seed, arm, direction, template):
    """One closed-loop episode; returns per-step trajectory, frames and per-chunk records."""
    obs = env.call("episode", seed)
    rng = np.random.default_rng(seed)          # same z_base sequence for every arm
    traj, frames, chunks, t, success = [], [], [], 0, False
    language = env.info["language"]
    while t < args.max_t:
        ctx = backend.context(policy_obs(obs, language))
        z_base = backend.sample_noise(rng)[0]
        base_actions = backend.to_env(backend.denoise(ctx, z_base[None])[0], ctx.state)
        steering = args.steer_from <= t < args.steer_until
        actions = chunk_actions(arm, backend, ctx, z_base, base_actions, direction, args.alpha,
                                template, steering)
        obs, images, rows = execute_traj(env, actions[:args.exec_steps], True)
        traj.append(rows)
        frames.extend(images[::args.gif_stride])
        chunks.append(dict(t=t, steering=bool(steering),
                           action_offset=(actions[:args.exec_steps] - base_actions[:args.exec_steps]).mean(0).tolist()))
        t += args.exec_steps
        if env.check_success():
            success = True
            break
    return np.concatenate(traj), frames, chunks, success, t


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "rollouts.npz").exists():
        raise FileExistsError(f"Existing results: {out / 'rollouts.npz'}; use a new --out")
    keys, templates, training = fit_templates(args.source, args.method)
    by_key = {k: t for k, t in zip(keys, templates)}
    for d in args.direction_list:
        if (d, args.alpha) not in by_key:
            raise ValueError(f"No template for {d} at alpha={args.alpha}; source has {sorted(set(keys))}")
    env = Simulator(args, out)
    started = time.monotonic()
    records = []
    meta = dict(args=vars(args), task=env.info["name"], prompt=env.info["language"],
                action_execution=ACTION_EXECUTION, training=training, arms=args.arm_list,
                same_task=(args.suite == training["source_args"]["suite"]
                           and args.task_id == training["source_args"]["task_id"]))
    try:
        backend = Pi0LiberoBackend(args.checkpoint, args.batch, args.num_steps)
        backend.invert = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no inversion in template_transfer (closed loop)"))
        if (backend.H, backend.internal_dim) != tuple(templates.shape[1:]):
            raise ValueError("Model and template noise shapes disagree")
        checked = False
        for ep in range(args.episodes):
            seed = args.seed + ep
            for direction in args.direction_list:
                template = by_key[(direction, args.alpha)]
                panels = []
                for arm in args.arm_list:
                    if arm == "baseline" and direction != args.direction_list[0]:
                        base = next(r for r in records if r["seed"] == seed and r["arm"] == "baseline")
                        panels.append(base["frames"])
                        continue
                    if not checked:
                        obs = env.call("episode", seed)
                        backend.check_sampler(backend.context(policy_obs(obs, env.info["language"])))
                        checked = True
                    t0 = time.monotonic()
                    traj, frames, chunks, success, steps = rollout(env, backend, args, seed, arm, direction, template)
                    records.append(dict(seed=seed, arm=arm, direction=direction if arm != "baseline" else "none",
                                        traj=traj, frames=frames, chunks=chunks, success=success, steps=steps))
                    panels.append(frames)
                    print(f"[template_transfer (closed loop)] seed={seed} {direction} {arm}: success={success} steps={steps} "
                          f"{time.monotonic() - t0:.0f}s", flush=True)
                gif = out / f"ep{seed}_{direction}_{'_'.join(args.arm_list)}.gif"
                _write_video(str(gif), panels, fps=10)  # stride 2 at 10 fps = 2x real time
                print(f"[template_transfer (closed loop)] wrote {gif.name}", flush=True)
                save(out, records, meta, started, completed=False)
        save(out, records, meta, started, completed=True)
    finally:
        env.close()
    from experiments.noise_action_map.template_transfer.analyze_rollout import analyze
    analyze(out / "rollouts.npz")


def save(out, records, meta, started, completed):
    T = max(len(r["traj"]) for r in records)
    traj = np.full((len(records), T, 8), np.nan, np.float32)
    for i, r in enumerate(records):
        traj[i, :len(r["traj"])] = r["traj"]
    meta = dict(meta, completed=completed, elapsed_s=time.monotonic() - started,
                chunks=[r["chunks"] for r in records])
    np.savez_compressed(out / "rollouts.npz", meta_json=np.asarray(json.dumps(meta)), traj=traj,
                        seed=np.asarray([r["seed"] for r in records]),
                        arm=np.asarray([r["arm"] for r in records]),
                        direction=np.asarray([r["direction"] for r in records]),
                        success=np.asarray([r["success"] for r in records]),
                        steps=np.asarray([r["steps"] for r in records]))


if __name__ == "__main__":
    main()
