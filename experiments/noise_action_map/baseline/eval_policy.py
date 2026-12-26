"""Baseline success rate of the unmodified pi0-LIBERO policy.

Rolls out the frozen policy (fresh Gaussian noise each chunk, no edits) on one
or more tasks of a LIBERO suite and records per-episode success. Use it to pick
a seen task the policy reliably solves and an unseen task where it fails,
before running the noise probe/transfer experiments on them.
"""

import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np

from rid.action_execution import ACTION_EXECUTION
from rid.pi0_libero import Pi0LiberoBackend
from rid.probe import Simulator, execute, policy_obs
from rid.recording import _write_video

# Matches OpenPI's examples/libero/main.py step budgets.
MAX_T = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300,
         "libero_10": 520, "libero_90": 400}
N_TASKS = {"libero_spatial": 10, "libero_object": 10, "libero_goal": 10,
           "libero_10": 10, "libero_90": 90}
# Suites in the pi0_libero fine-tuning data; libero_90 was held out.
TRAINED_SUITES = {"libero_spatial", "libero_object", "libero_goal", "libero_10"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--sim-python", required=True)
    p.add_argument("--suite", default="libero_goal", choices=sorted(MAX_T))
    p.add_argument("--task-ids", default="0",
                   help="Comma-separated task ids, or 'all' for the whole suite")
    p.add_argument("--episodes", type=int, default=10, help="Episodes per task (distinct init states)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-t", type=int, default=None, help="Default: OpenPI budget for the suite")
    p.add_argument("--exec-steps", type=int, default=5, help="Actions executed per chunk (OpenPI replan_steps)")
    p.add_argument("--num-steps", type=int, default=10)
    p.add_argument("--save-videos", type=int, default=2, help="GIFs per task (first N episodes)")
    args = p.parse_args(argv)
    if args.task_ids == "all":
        args.task_list = list(range(N_TASKS[args.suite]))
    else:
        try:
            args.task_list = [int(t) for t in args.task_ids.split(",")]
        except ValueError:
            p.error("--task-ids must be comma-separated integers or 'all'")
    if not args.task_list or any(not 0 <= t < N_TASKS[args.suite] for t in args.task_list):
        p.error(f"{args.suite} task ids must be in [0, {N_TASKS[args.suite]})")
    if args.max_t is None:
        args.max_t = MAX_T[args.suite]
    for name in ("episodes", "max_t", "exec_steps", "num_steps"):
        if getattr(args, name) < 1:
            p.error(f"--{name.replace('_', '-')} must be positive")
    if args.seed < 0 or args.save_videos < 0:
        p.error("seed and save-videos must be nonnegative")
    args.task_id = args.task_list[0]  # Read by the launcher's --check.
    return args


def rollout(env, backend, prompt, seed, max_t, exec_steps, video):
    obs = env.call("episode", seed)
    rng = np.random.default_rng(seed)
    frames, t = [], 0
    while t < max_t:
        ctx = backend.context(policy_obs(obs, prompt))
        z = backend.sample_noise(rng)[0]
        actions = backend.to_env(backend.denoise(ctx, z[None])[0], ctx.state)
        obs, images = execute(env, actions[:exec_steps], video)
        frames.extend(images)
        t += exec_steps
        if env.check_success():
            return True, t, frames
    return False, t, frames


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "eval.json").exists():
        raise FileExistsError(f"Existing results: {out / 'eval.json'}; use a new --out")
    backend = Pi0LiberoBackend(args.checkpoint, 1, args.num_steps)
    exec_steps = min(args.exec_steps, backend.H)
    report = dict(args={k: v for k, v in vars(args).items() if k != "task_list"},
                  suite=args.suite, seen_suite=args.suite in TRAINED_SUITES,
                  action_execution=ACTION_EXECUTION, exec_steps=exec_steps, tasks=[])
    checked = False
    for task_id in args.task_list:
        task_args = copy.copy(args)
        task_args.task_id = task_id
        task_dir = out / f"task{task_id:02d}"
        task_dir.mkdir(exist_ok=True)
        env = Simulator(task_args, task_dir)
        try:
            info = env.info
            if args.episodes > info["init_count"]:
                print(f"[eval] warning: {args.episodes} episodes > {info['init_count']} init states; "
                      "init states will repeat", flush=True)
            episodes = []
            for ep in range(args.episodes):
                seed = args.seed + ep
                if not checked:
                    backend.check_sampler(backend.context(policy_obs(env.call("episode", seed), info["language"])))
                    checked = True
                start = time.time()
                video = ep < args.save_videos
                success, steps, frames = rollout(env, backend, info["language"], seed,
                                                 args.max_t, exec_steps, video)
                if video and frames:
                    _write_video(str(task_dir / f"ep{ep:02d}_{'success' if success else 'fail'}.gif"), [frames])
                episodes.append(dict(seed=seed, init_index=seed % info["init_count"],
                                     success=success, steps=steps, seconds=round(time.time() - start, 1)))
                print(f"[eval] task {task_id} ep {ep}: {'SUCCESS' if success else 'fail'} "
                      f"in {steps} steps", flush=True)
        finally:
            env.close()
        rate = float(np.mean([e["success"] for e in episodes]))
        report["tasks"].append(dict(task_id=task_id, name=info["name"], language=info["language"],
                                    success_rate=rate, episodes=episodes))
        print(f"[eval] task {task_id} '{info['language']}': {rate:.0%} success", flush=True)
        (out / "eval.json").write_text(json.dumps(report, indent=2) + "\n")

    lines = [f"# pi0-LIBERO baseline: {args.suite} "
             f"({'seen in training' if report['seen_suite'] else 'NOT in training data'})", "",
             f"{args.episodes} episodes per task, max_t={args.max_t}, exec_steps={exec_steps}", "",
             "| task | success | instruction |", "|---:|---:|---|"]
    for t in report["tasks"]:
        lines.append(f"| {t['task_id']} | {t['success_rate']:.0%} | {t['language']} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
