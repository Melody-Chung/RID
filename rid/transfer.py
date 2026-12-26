"""Evaluate frozen mean direction noise on unseen LIBERO initial states.

No target-state inversion or fitting is permitted. See
scripts/launch.sh (PI0_EXPERIMENT_MODULE=rid.transfer); see
experiments/noise_action_map/flow_inversion/run_1c_unseen_state.sh.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from rid.metrics import motion
from rid.noise_transfer import candidates, fit_templates, new_episode_seeds, EDITORS
from rid.action_execution import ACTION_EXECUTION, require_current_execution
from rid.pi0_libero import Pi0LiberoBackend
from rid.probe import Simulator, policy_obs, snapshot, restore, execute
from rid.recording import Store, _small_image, _write_video

ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", default=str(ROOT / "runs/noise_action_map/flow_inversion/1a_probe/probe.npz"))
    p.add_argument("--method", default="inv:flowdagger",
                   help="Inversion editor in the source probe whose noise builds the templates "
                        "(inv:frs, inv:flowdagger, inv:unisteer)")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sim-python", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--suite", default=None, help="Default: source task suite")
    p.add_argument("--task-id", type=int, default=None, help="Default: source task id")
    p.add_argument("--episodes", type=int, default=15)
    p.add_argument("--max-states", type=int, default=50)
    p.add_argument("--states-per-episode", type=int, default=4)
    p.add_argument("--seed-start", type=int, default=None, help="Automatically skip training init states")
    p.add_argument("--control-seed", type=int, default=12345)
    p.add_argument("--max-t", type=int, default=300)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--num-steps", type=int, default=None, help="Must match source sampler")
    p.add_argument("--exec-steps", type=int, default=None, help="Default: source branch execution steps")
    p.add_argument("--advance-steps", type=int, default=None,
                   help="steps the rollout advances between probed states (default: --exec-steps; max H)")
    p.add_argument("--save-videos", type=int, default=1)
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args(argv)
    source = Path(args.source).expanduser().resolve()
    if not source.is_file():
        p.error(f"Training probe missing: {source}")
    with np.load(source, allow_pickle=False) as d:
        meta = json.loads(str(d["meta_json"]))
    try:
        require_current_execution(meta)
    except ValueError as e:
        p.error(str(e))
    cfg = meta["args"]
    if Path(args.checkpoint).expanduser().resolve() != Path(cfg["checkpoint"]).expanduser().resolve():
        p.error("Use the same checkpoint as the source probe")
    args.source = str(source)
    args.suite = cfg["suite"] if args.suite is None else args.suite
    args.task_id = cfg["task_id"] if args.task_id is None else args.task_id
    source_steps = cfg.get("num_steps", 10)
    args.num_steps = source_steps if args.num_steps is None else args.num_steps
    if args.num_steps != source_steps:
        p.error("--num-steps must match the source probe")
    args.exec_steps = meta["exec_steps"] if args.exec_steps is None else args.exec_steps
    for name in ("episodes", "max_states", "states_per_episode", "max_t", "batch", "num_steps", "exec_steps"):
        if getattr(args, name) < 1:
            p.error(f"--{name.replace('_', '-')} must be positive")
    if args.exec_steps > int(meta["H"]):
        p.error("--exec-steps exceeds the source action horizon")
    if args.task_id < 0 or args.control_seed < 0 or args.save_videos < 0:
        p.error("task-id, control-seed and save-videos must be nonnegative")
    if args.advance_steps is not None and args.advance_steps < 1:
        p.error("--advance-steps must be positive")
    if args.seed_start is not None and args.seed_start < 0:
        p.error("--seed-start must be nonnegative")
    if args.max_states > args.episodes * args.states_per_episode:
        print("[transfer] max-states is a cap; configured episode capacity is smaller", flush=True)
    return args


def forbid_inversion(*args, **kwargs):
    raise RuntimeError("Target-state inversion is forbidden in the frozen noise transfer experiment")


def main(argv=None):
    args = parse_args(argv)
    keys, templates, training = fit_templates(args.source, args.method)
    out = Path(args.out).expanduser().resolve()
    if (out / "transfer.npz").exists() or (out / "templates.npz").exists():
        raise FileExistsError(f"Existing transfer artifacts: {out}; use a new --out")
    out.mkdir(parents=True, exist_ok=True)
    if not args.no_plots:
        pass  # Fail before model loading if reporting deps are missing.
    same_task = (args.suite == training["source_args"]["suite"]
                 and args.task_id == training["source_args"]["task_id"])
    env = Simulator(args, out)
    started = time.monotonic()
    store = Store()
    count = 0
    try:
        seeds = new_episode_seeds(training["train_episode_seeds"], env.info["init_count"],
                                  args.episodes, args.seed_start, same_task)
        meta = dict(args=vars(args), training=training, test_episode_seeds=seeds,
                    action_execution=ACTION_EXECUTION,
                    test_init_indices=[s % env.info["init_count"] for s in seeds],
                    blocked_train_init_indices=(sorted({s % env.info["init_count"]
                                                       for s in training["train_episode_seeds"]})
                                                if same_task else []),
                    same_task=same_task, task=env.info["name"], prompt=env.info["language"],
                    protocol="frozen mean(z_direction-z_none), added to fresh Gaussian z_base",
                    target_state_inversions=0, template_scale=1.0,
                    editors=list(EDITORS), directions=list(dict.fromkeys(k[0] for k in keys)),
                    alphas=sorted({float(k[1]) for k in keys}), H=training["H"], env_dim=7,
                    exec_steps=args.exec_steps, n_states=0, completed=False)
        np.savez_compressed(out / "templates.npz", templates=templates,
                            directions=np.asarray([k[0] for k in keys]),
                            alphas=np.asarray([k[1] for k in keys]),
                            training_json=np.asarray(json.dumps(training)))
        (out / "protocol.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"[transfer] frozen templates: {len(keys)}; training states={training['train_states']}")
        print(f"[transfer] unseen test episode seeds={seeds}; initial indices={meta['test_init_indices']}")
        backend = Pi0LiberoBackend(args.checkpoint, args.batch, args.num_steps)
        backend.invert = forbid_inversion
        if (backend.H, backend.internal_dim) != tuple(templates.shape[1:]):
            raise ValueError("Model and frozen template noise shapes disagree")
        for ep, seed in enumerate(seeds):
            if count >= args.max_states:
                break
            obs = env.call("episode", seed)
            if ep == 0:
                meta["branch_check"] = env.call("verify")
                backend.check_sampler(backend.context(policy_obs(obs, env.info["language"])))
            rng = np.random.default_rng(seed)
            t, taken = 0, 0
            while t < args.max_t and taken < args.states_per_episode and count < args.max_states:
                ctx = backend.context(policy_obs(obs, env.info["language"]))
                z_base = backend.sample_noise(rng)[0]
                base_internal = backend.denoise(ctx, z_base[None])[0]
                base_actions = backend.to_env(base_internal, ctx.state)
                snap = snapshot(env)
                base_obs, base_frames = execute(env, base_actions[:args.exec_steps],
                                                frames=count < args.save_videos)
                restore(env, snap)
                si = store.state(episode_seed=seed, init_index=seed % env.info["init_count"], t=t,
                                 phase="rollout", z_base=z_base, base_internal=base_internal,
                                 base_env=base_actions, robot_state=ctx.state,
                                 hand=np.asarray(obs["robot0_eef_pos"]),
                                 base_hand_end=np.asarray(base_obs["robot0_eef_pos"]),
                                 image=_small_image(ctx.obs["observation/image"]))
                generation_start = time.monotonic()
                requests = candidates(backend, ctx, z_base, base_actions, keys, templates,
                                      [args.control_seed, seed, t])
                generation_s = time.monotonic() - generation_start
                panels = {}
                for r in requests:
                    video = count < args.save_videos and r["alpha"] == max(meta["alphas"])
                    if r["editor"] == "baseline":
                        edited, frames = base_obs, base_frames
                    else:
                        restore(env, snap)
                        edited, frames = execute(env, r["actions"][:args.exec_steps], video)
                    disp, rot_disp, grip_disp = motion(edited, base_obs)
                    if not np.isfinite(disp).all():
                        raise FloatingPointError("Nonfinite branch displacement")
                    if video:
                        panels.setdefault(r["direction"], {})[r["editor"]] = frames
                    store.case(state_idx=si, editor=r["editor"], direction=r["direction"],
                               applied_direction=r["applied_direction"], alpha=r["alpha"],
                               z=(r["z"] if r["z"] is not None else np.full_like(z_base, np.nan)),
                               noise_delta=(r["noise_delta"] if r["noise_delta"] is not None
                                            else np.full_like(z_base, np.nan)),
                               actions=r["actions"], ref=r["ref"], disp=disp,
                               rot_disp=rot_disp, grip_disp=float(grip_disp),
                               recon_mse=float(np.mean((r["actions"] - r["ref"]) ** 2)),
                               clip_frac=r["clip_frac"],
                               grip_change=float(np.mean(np.abs(r["actions"][:, -1] - base_actions[:, -1]))))
                for direction, branches in panels.items():
                    _write_video(str(out / f"state{si:03d}_{direction}_{'_'.join(EDITORS)}.gif"),
                                 [branches[e] for e in EDITORS])
                restore(env, snap)
                env.call("release", snap)
                advance = min(args.advance_steps or args.exec_steps, len(base_actions))
                obs, _ = execute(env, base_actions[:advance])
                count, taken, t = count + 1, taken + 1, t + advance
                meta.update(n_states=count, elapsed_s=time.monotonic() - started)
                store.save(str(out / "transfer.npz"), meta)
                print(f"[transfer] {count}/{args.max_states} states; episode={seed}; t={t}; "
                      f"denoise candidates={generation_s:.2f}s; target inversions=0", flush=True)
                if env.check_success():
                    break
        if count == 0:
            raise RuntimeError("No transfer states collected")
        meta.update(completed=True, elapsed_s=time.monotonic() - started)
        store.save(str(out / "transfer.npz"), meta)
        (out / "protocol.json").write_text(json.dumps(meta, indent=2) + "\n")
    finally:
        env.close()
    from rid.analyze_transfer import analyze
    analyze(out / "transfer.npz", plots=not args.no_plots)
    print(f"[transfer] finished; report: {out / 'summary.md'}")


if __name__ == "__main__":
    main()
