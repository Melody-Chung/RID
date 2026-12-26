"""direction_templates, single state: inverted direction noises next to the Gaussian prior they are sampled from.

For each chosen time t of one episode (states reached by pi0's own rollout, the same states and noise
as the direction_templates probe: same episode seed, noise RNG, advance and branch check):
  edits     12 directions (+-x, +-y, +-z, +-rx, +-ry, +-rz) x several alphas: offset pi0's chunk,
            invert to noise (default FlowDAgger), decode, execute K steps from the snapshot
  z_none    inversion of pi0's own chunk (the reference point of dz = z_dir - z_none)
  samples   N fresh z ~ N(0, I): decode, execute K steps from the same snapshot
  GIFs      pi0's own branch next to each edit and next to Gaussian samples (whole chunk executed)
Output: single_state.npz (+ GIFs), then analyze_single_state.py -> analysis/.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from rid.action_execution import ACTION_EXECUTION
from rid.directions import NONE
from rid.editors import Request, build_editors
from rid.metrics import motion
from rid.pi0_libero import Pi0LiberoBackend
from rid.probe import Simulator, execute, execute_traj, policy_obs, restore, snapshot
from experiments.noise_action_map.direction_templates.analyze_single_state import NONE_LABEL, calibrate, classify, motion6

DIRECTIONS = "+x,-x,+y,-y,+z,-z,+rx,-rx,+ry,-ry,+rz,-rz"
DEFAULT_PROBE = "runs/noise_action_map/direction_templates/elements/probe/probe.npz"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sim-python", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--suite", default="libero_goal")
    p.add_argument("--task-id", type=int, default=0)
    p.add_argument("--episode-seed", type=int, default=0)
    p.add_argument("--times", default="0,30", help="env steps of the states (multiples of --advance)")
    p.add_argument("--advance", type=int, default=10, help="steps pi0 executes per re-plan in the rollout")
    p.add_argument("--directions", default=DIRECTIONS)
    p.add_argument("--alphas", default="0.02,0.05,0.1,0.25,0.5")
    p.add_argument("--ref-alpha", type=float, default=0.25, help="edit strength used to label sample motions")
    p.add_argument("--method", default="inv:flowdagger")
    p.add_argument("--samples", type=int, default=200)
    p.add_argument("--exec-steps", type=int, default=10, help="steps per branch for the measurements")
    p.add_argument("--gif-steps", type=int, default=50, help="steps per branch in the GIFs")
    p.add_argument("--gif-alpha", type=float, default=0.5)
    p.add_argument("--gif-size", type=int, default=160)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--num-steps", type=int, default=10)
    p.add_argument("--fp-per-step", type=int, default=5)
    p.add_argument("--unisteer-iters", type=int, default=16)
    p.add_argument("--max-t", type=int, default=300)
    p.add_argument("--probe", default=DEFAULT_PROBE, help="direction_templates probe.npz to check z_base against ('' skips)")
    args = p.parse_args(argv)
    args.time_list = sorted({int(t) for t in args.times.split(",") if t != ""})
    args.direction_list = [d for d in args.directions.split(",") if d]
    args.alpha_list = sorted({float(a) for a in args.alphas.split(",") if a})
    if not args.time_list or any(t < 0 or t % args.advance for t in args.time_list):
        p.error("--times must be nonnegative multiples of --advance")
    if not args.alpha_list or min(args.alpha_list) <= 0:
        p.error("--alphas must be positive")
    if args.gif_alpha not in args.alpha_list:
        p.error("--gif-alpha must be one of --alphas")
    if any(d[1:] not in ("x", "y", "z", "rx", "ry", "rz") for d in args.direction_list):
        p.error("--directions: translations and rotations only (+x ... -rz)")
    if args.samples < 10 or args.exec_steps < 1 or args.gif_steps < 1:
        p.error("--samples >= 10, --exec-steps and --gif-steps positive")
    return args


def labeled_gif(path, panels, captions, size=160, fps=15):
    """Side-by-side GIF with a caption on top of each panel."""
    import imageio
    from PIL import Image, ImageDraw
    T = max(len(p) for p in panels)
    frames = []
    for t in range(T):
        row = []
        for frames_, caption in zip(panels, captions):
            img = Image.fromarray(np.asarray(frames_[min(t, len(frames_) - 1)], np.uint8)).resize((size, size))
            canvas = Image.new("RGB", (size, size + 18), "white")
            canvas.paste(img, (0, 18))
            ImageDraw.Draw(canvas).text((4, 3), caption, fill=(20, 20, 20))
            row.append(np.asarray(canvas))
        frames.append(np.concatenate(row, axis=1))
    imageio.mimsave(path, frames, fps=fps)


def branch(env, snap, actions, base_obs):
    restore(env, snap)
    obs, _, _ = execute_traj(env, actions)
    disp, rot, grip = motion(obs, base_obs)
    return disp, rot, grip


def film(env, snap, actions):
    restore(env, snap)
    _, frames, _ = execute_traj(env, actions, True)
    return frames


def probe_state(env, backend, editor, args, out, t, ctx, z, internal, base, rec):
    K, G = args.exec_steps, args.gif_steps
    snap = snapshot(env)
    base_obs, _, _ = execute_traj(env, base[:K])
    restore(env, snap)
    reqs = [Request(d, a) for d in args.direction_list for a in args.alpha_list] + [Request(NONE, 0.0)]
    t0 = time.monotonic()
    results = editor(backend, ctx, z, internal, base, reqs)
    print(f"[single] t={t}: {len(reqs)} inversions in {time.monotonic() - t0:.0f}s", flush=True)
    D, A = len(args.direction_list), len(args.alpha_list)
    e = dict(z=[], actions=[], disp=[], rot=[], grip=[], recon=[])
    for req, res in zip(reqs[:-1], results[:-1]):
        disp, rot, grip = branch(env, snap, res["actions"][:K], base_obs)
        for key, val in dict(z=res["z"], actions=res["actions"], disp=disp, rot=rot, grip=grip,
                             recon=res["recon_mse"]).items():
            e[key].append(val)
    e = {k: np.asarray(v).reshape(D, A, *np.asarray(v).shape[1:]) for k, v in e.items()}
    rng = np.random.default_rng([args.episode_seed, t, 2])      # separate from the rollout's noise
    Z = backend.sample_noise(rng, args.samples)
    X = backend.denoise(ctx, Z)
    acts = np.stack([backend.to_env(x, ctx.state) for x in X])
    g = dict(disp=[], rot=[], grip=[])
    t0 = time.monotonic()
    for a in acts:
        disp, rot, grip = branch(env, snap, a[:K], base_obs)
        g["disp"].append(disp)
        g["rot"].append(rot)
        g["grip"].append(grip)
    print(f"[single] t={t}: {args.samples} Gaussian branches in {time.monotonic() - t0:.0f}s", flush=True)
    g = {k: np.asarray(v) for k, v in g.items()}
    for key, val in dict(t=t, hand=np.asarray(base_obs["robot0_eef_pos"]), z_base=z, z_none=results[-1]["z"],
                         base_env=base, image=np.asarray(ctx.obs["observation/image"])).items():
        rec["s_" + key].append(val)
    for key, val in e.items():
        rec["e_" + key].append(val)
    rec["g_z"].append(Z)
    rec["g_actions"].append(acts)
    for key, val in g.items():
        rec["g_" + key].append(val)

    # GIFs: whole chunk, pi0's own branch on the left.
    caption = f"pi0 (z_base) t={t}"
    base_frames = film(env, snap, base[:G])
    ai = args.alpha_list.index(args.gif_alpha)
    edit_frames = {}
    for i, d in enumerate(args.direction_list):
        edit_frames[d] = film(env, snap, e["actions"][i, ai][:G])
        labeled_gif(str(out / f"t{t:03d}_inv_{d}_a{args.gif_alpha:g}.gif"), [base_frames, edit_frames[d]],
                    [caption, f"inverted {d}, alpha {args.gif_alpha:g}"], args.gif_size)
    for group, names in (("translation", ("+x", "-x", "+y", "-y", "+z", "-z")),
                         ("rotation", ("+rx", "-rx", "+ry", "-ry", "+rz", "-rz"))):
        names = [d for d in names if d in edit_frames]
        if names:
            labeled_gif(str(out / f"t{t:03d}_overview_{group}.gif"), [base_frames] + [edit_frames[d] for d in names],
                        [caption] + [f"{d} a={args.gif_alpha:g}" for d in names], args.gif_size)
    ref = int(np.argmin(np.abs(np.asarray(args.alpha_list) - args.ref_alpha)))
    C, scale = calibrate(motion6(e["disp"], e["rot"]), args.direction_list, ref)
    labels, cos, eq, _ = classify(motion6(g["disp"], g["rot"]), C, scale, args.direction_list, args.alpha_list[ref])
    for label in args.direction_list + [NONE_LABEL]:
        idx = np.flatnonzero(labels == label)
        if not len(idx):
            continue
        best = idx[np.argmax(cos[idx] * np.minimum(eq[idx] / args.alpha_list[ref], 1.0))] if label != NONE_LABEL else idx[0]
        labeled_gif(str(out / f"t{t:03d}_gauss_{label}_s{best:03d}.gif"),
                    [base_frames, film(env, snap, acts[best][:G])],
                    [caption, f"sample {best}: {label} (~a={eq[best]:.2f})"], args.gif_size)
    labeled_gif(str(out / f"t{t:03d}_gauss_random.gif"),
                [base_frames] + [film(env, snap, acts[i][:G]) for i in range(5)],
                [caption] + [f"sample {i}: {labels[i]}" for i in range(5)], args.gif_size)
    restore(env, snap)
    env.call("release", snap)


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "single_state.npz").exists():
        raise FileExistsError(f"Existing results: {out / 'single_state.npz'}; use a new --out")
    rec = {k: [] for k in ("s_t", "s_hand", "s_z_base", "s_z_none", "s_base_env", "s_image", "e_z", "e_actions",
                           "e_disp", "e_rot", "e_grip", "e_recon", "g_z", "g_actions", "g_disp", "g_rot", "g_grip")}
    env = Simulator(args, out)
    started = time.monotonic()
    meta = dict(args={k: v for k, v in vars(args).items()}, task=env.info["name"], prompt=env.info["language"],
                suite=args.suite, task_id=args.task_id, episode_seed=args.episode_seed, method=args.method,
                directions=args.direction_list, alphas=args.alpha_list, ref_alpha=args.ref_alpha,
                samples=args.samples, exec_steps=args.exec_steps, action_execution=ACTION_EXECUTION)
    try:
        backend = Pi0LiberoBackend(args.checkpoint, args.batch, args.num_steps, args.fp_per_step, args.unisteer_iters)
        editor = build_editors(args.method, "offset", "keep_base")[0]
        meta["H"] = backend.H
        language = env.info["language"]
        obs = env.call("episode", args.episode_seed)
        meta["branch_check"] = env.call("verify")               # as the probe does, so the states match
        backend.check_sampler(backend.context(policy_obs(obs, language)))
        rng = np.random.default_rng(args.episode_seed)
        t = 0
        for target in args.time_list:
            while True:
                ctx = backend.context(policy_obs(obs, language))
                z = backend.sample_noise(rng)[0]
                internal = backend.denoise(ctx, z[None])[0]
                base = backend.to_env(internal, ctx.state)
                if t == target:
                    break
                obs, _ = execute(env, base[:args.advance])
                t += args.advance
            probe_state(env, backend, editor, args, out, t, ctx, z, internal, base, rec)
            obs, _ = execute(env, base[:args.advance])
            t += args.advance
        arrays = {k: np.asarray(v) for k, v in rec.items()}
        if args.probe and Path(args.probe).is_file():
            with np.load(args.probe) as p:
                diffs = []
                for i, tt in enumerate(arrays["s_t"]):
                    j = np.flatnonzero((p["s_episode_seed"] == args.episode_seed) & (p["s_t"] == tt))
                    if len(j):
                        diffs.append(float(np.max(np.abs(p["s_z_base"][j[0]] - arrays["s_z_base"][i]))))
                meta["probe_check"] = (f"max |Δz_base| = {max(diffs):.2g} over {len(diffs)} states"
                                       if diffs else "no matching probe state")
        meta.update(elapsed_s=time.monotonic() - started, completed=True)
        np.savez_compressed(out / "single_state.npz", meta_json=np.asarray(json.dumps(meta)), **arrays)
        print(f"[single] saved {out / 'single_state.npz'} in {(time.monotonic() - started) / 60:.1f} min", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
