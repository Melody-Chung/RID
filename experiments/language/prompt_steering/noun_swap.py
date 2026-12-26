"""prompt_steering D: does pi0 read the object noun? Same scene, same noises, only the noun in the prompt changes.

For each task scene and each graspable object X on the table, two phrasings:
  own     the task's own sentence with X in place of its target ("pick up the X and put it in the tray")
  suite   the LIBERO-Object training phrasing "pick up the X and place it in the basket"
Open loop  (init states of --open-seeds): K noises shared across prompts; pi0's 50-step chunk -> predicted
           horizontal endpoint -> nearest object. Does the predicted target follow the noun?
Closed loop (--closed-seeds): pi0 alone with that prompt, 8-step chunks, until some object is lifted > 5 cm
           or --max-t. Which object did it pick up? One GIF per episode.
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

CONTAINERS = ("basket", "tray", "plate", "bowl")


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--open-seeds", default="100-109")
    p.add_argument("--closed-seeds", default="100-102")
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--skip-closed", action="store_true")
    extra, rest = p.parse_known_args(sys.argv[1:] if argv is None else argv)
    args = rollout_args(rest + ["--planner", "none", "--steer", "none"])
    rng = lambda s: list(range(int(s.split("-")[0]), int(s.split("-")[1]) + 1)) if "-" in s else [int(x) for x in s.split(",")]
    args.open_seeds, args.closed_seeds, args.k = rng(extra.open_seeds), rng(extra.closed_seeds), extra.k
    args.skip_closed = extra.skip_closed
    return args


def noun(body):
    return body.rsplit("_", 1)[0].replace("_", " ")


def objects_cm(env):
    s = env.call("scene")
    return {k: np.asarray(v) * 100 for k, v in s["bodies"].items()}, s["objects_of_interest"]


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    backend = Pi0LiberoBackend(args.checkpoint, args.batch, args.num_steps)
    mapper = NoiseMapper(calibrate(args.probe), backend.H, backend.internal_dim)
    disp = lambda a, n: np.array([mapper.predicted_motion(a[:n])[ax] for ax in ("x", "y", "z")])
    md = ["# prompt_steering D: noun swap (does pi0 read the object noun?)", "", f"Model config: {backend.config_name}, horizon {backend.H}", ""]
    summary = {}
    for task in args.task_list:
        args.task_id = task
        tdir = out / f"{args.suite}_{task}"
        tdir.mkdir(exist_ok=True)
        env = Simulator(args, tdir)
        try:
            lang = env.info["language"]
            obs = env.call("episode", args.open_seeds[0])
            if task == args.task_list[0]:
                backend.check_sampler(backend.context(policy_obs(obs, lang)))   # raises on any mismatch
            objs, interest = objects_cm(env)
            target = noun(interest[0])
            items = [k for k in objs if not any(c in k for c in CONTAINERS)]
            prompts = {}
            for k in items:
                prompts[(k, "own")] = lang.replace(target, noun(k))
                prompts[(k, "suite")] = f"pick up the {noun(k)} and place it in the basket"
            md += [f"## Task {task}: \"{lang}\"", "", f"Objects: {', '.join(items)}; true target {interest[0]}", ""]
            # ---------- open loop
            counts = {key: {k: 0 for k in items} for key in prompts}
            aims = {key: {k: 0 for k in items} for key in prompts}
            for seed in args.open_seeds:
                obs = env.call("episode", seed)
                objs, _ = objects_cm(env)
                hand = np.asarray(obs["robot0_eef_pos"]) * 100
                Z = backend.sample_noise(np.random.default_rng(seed), args.k)
                for key, p in prompts.items():
                    ctx = backend.context(policy_obs(obs, p))
                    X = backend.denoise(ctx, Z)
                    for x in X:
                        a = backend.to_env(x, ctx.state)
                        end = hand + disp(a, backend.H)
                        near = min(items, key=lambda k: np.linalg.norm((objs[k] - end)[:2]))
                        counts[key][near] += 1
                        d = disp(a, min(backend.H, 10))[:2]
                        cosv = lambda k: float(d @ (objs[k] - hand)[:2] / (np.linalg.norm(d) * np.linalg.norm((objs[k] - hand)[:2]) + 1e-9))
                        aims[key][max(items, key=cosv)] += 1
            tot = len(args.open_seeds) * args.k
            md += ["### Open loop: object nearest to pi0's predicted 50-step endpoint (share of "
                   f"{len(args.open_seeds)} init states x {args.k} noises)", "",
                   "| prompt noun | phrasing | " + " | ".join(noun(k) for k in items) + " | follows noun |",
                   "|---|---|" + "---:|" * (len(items) + 1)]
            for (k, ph), c in counts.items():
                md.append(f"| {noun(k)} | {ph} | " + " | ".join(f"{c[j] / tot:.0%}" for j in items) +
                          f" | {'yes' if max(c, key=c.get) == k else 'no'} |")
            summary[f"{task}/open"] = {f"{k}/{ph}": {j: c[j] / tot for j in items} for (k, ph), c in counts.items()}
            md += ["", f"### Open loop (horizon-free): object best aligned with the first {min(backend.H, 10)} "
                       f"predicted steps (horizontal direction)", "",
                   "| prompt noun | phrasing | " + " | ".join(noun(k) for k in items) + " | follows noun |",
                   "|---|---|" + "---:|" * (len(items) + 1)]
            for (k, ph), c in aims.items():
                md.append(f"| {noun(k)} | {ph} | " + " | ".join(f"{c[j] / tot:.0%}" for j in items) +
                          f" | {'yes' if max(c, key=c.get) == k else 'no'} |")
            summary[f"{task}/aim"] = {f"{k}/{ph}": {j: c[j] / tot for j in items} for (k, ph), c in aims.items()}
            (out / "summary.md").write_text("\n".join(md) + "\n")
            if args.skip_closed:
                md.append("")
                continue
            # ---------- closed loop
            md += ["", f"### Closed loop: object pi0 actually lifted (> 5 cm), max {args.max_t} steps, "
                       f"seeds {args.closed_seeds}", "",
                   "| prompt noun | phrasing | lifted per seed | correct |", "|---|---|---|---:|"]
            closed = {}
            for key, p in prompts.items():
                res = []
                for seed in args.closed_seeds:
                    t0 = time.monotonic()
                    obs = env.call("episode", seed)
                    objs0, _ = objects_cm(env)
                    rng = np.random.default_rng(seed)
                    t, lifted, frames = 0, None, []
                    while t < args.max_t and lifted is None:
                        ctx = backend.context(policy_obs(obs, p))
                        a = backend.to_env(backend.denoise(ctx, backend.sample_noise(rng))[0], ctx.state)
                        obs, images, _ = execute_traj(env, a[:8], True)
                        frames.extend(images[::2])
                        t += 8
                        objs, _ = objects_cm(env)
                        up = [k for k in items if objs[k][2] - objs0[k][2] > 5]
                        if up:
                            lifted = max(up, key=lambda k: objs[k][2] - objs0[k][2])
                    res.append(lifted or "none")
                    _write_video(str(tdir / f"{key[1]}_{key[0]}_ep{seed}_{lifted or 'none'}.gif"), [frames], fps=10)
                    print(f"[prompt_steering] task={task} prompt='{p}' seed={seed}: lifted={lifted} t={t} "
                          f"{time.monotonic() - t0:.0f}s", flush=True)
                closed[f"{key[0]}/{key[1]}"] = res
                md.append(f"| {noun(key[0])} | {key[1]} | {', '.join(noun(r) if r != 'none' else '-' for r in res)} | "
                          f"{sum(r == key[0] for r in res)}/{len(res)} |")
                (out / "summary.md").write_text("\n".join(md) + "\n")
            summary[f"{task}/closed"] = closed
            md.append("")
        finally:
            env.close()
    (out / "summary.md").write_text("\n".join(md) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
