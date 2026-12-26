"""grasp_words Phase 1: does a grasp-mode modifier in the prompt change how the policy grasps? (decode only)

Prompts per task: the task sentence with a modifier inserted after "pick up the X" (MODIFIERS below).
Open loop   init states --open-seeds; the scripted TOP approach (grasp.run_scripted, no policy) drives the robot to
            the object; every EXEC steps until the gripper would close, the same K noises are decoded under every
            prompt. Stored: chunks (S, P, K, H, 7), noises, observation images / state (for inverting later).
Closed loop init states --closed-seeds; the policy alone with each of --closed-prompts, EXEC-step re-plans,
            until an object is lifted > 5 cm or --max-t. Every re-plan decodes K noises (batch) and executes
            sample 0; all K chunks are kept (first E rows) for the natural spread. Trajectory, gripper commands
            and object positions are stored so the grasp mode can be re-classified offline.
Report: analyze_prompt.py (also run at the end for this model).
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
from experiments.language.grasp_words import analyze_prompt
from experiments.language.grasp_words import grasp as G
from experiments.language.grasp_words.feasibility import robot_base_xy, seed_list

MODIFIERS = {"base": "", "top_1": "from the top", "top_2": "from above", "top_3": "with a top-down grasp",
             "side_1": "from the side", "side_2": "from its side", "side_3": "with a side grasp",
             "ctl_blue": "from the blue", "ctl_careful": "carefully"}
CONTAINERS = ("basket", "tray", "plate", "bowl")
E_KEEP = 10


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sim-python", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tasks", default="libero_90:46,libero_90:58,libero_object:0,libero_object:4")
    p.add_argument("--open-seeds", default="100-104")
    p.add_argument("--closed-seeds", default="100-104")
    p.add_argument("--prompts", default=",".join(MODIFIERS))
    p.add_argument("--closed-prompts", default="base,top_1,side_1,side_2,side_3,ctl_blue")
    p.add_argument("--k", type=int, default=8, help="noises per state (open loop) / per re-plan (closed loop)")
    p.add_argument("--exec-steps", type=int, default=8)
    p.add_argument("--open-every", type=int, default=8, help="open loop: steps between probed states")
    p.add_argument("--max-t", type=int, default=200)
    p.add_argument("--num-steps", type=int, default=10)
    p.add_argument("--gifs", type=int, default=1, help="closed loop: GIFs for the first N seeds per prompt")
    p.add_argument("--skip-open", action="store_true")
    p.add_argument("--skip-closed", action="store_true")
    args = p.parse_args(sys.argv[1:] if argv is None else argv)
    args.task_list = [(t.split(":")[0], int(t.split(":")[1])) for t in args.tasks.split(",") if t]
    args.open_seed_list, args.closed_seed_list = seed_list(args.open_seeds), seed_list(args.closed_seeds)
    args.prompt_keys = [k for k in args.prompts.split(",") if k]
    args.closed_keys = [k for k in args.closed_prompts.split(",") if k]
    bad = [k for k in args.prompt_keys + args.closed_keys if k not in MODIFIERS]
    if bad or "base" not in args.prompt_keys:
        p.error(f"unknown prompt keys {bad} (known: {list(MODIFIERS)}); 'base' is required")
    args.suite, args.task_id = args.task_list[0]
    return args


def noun(body):
    return body.rsplit("_", 1)[0].replace("_", " ")


def make_prompts(lang, target, keys):
    key = f"pick up the {noun(target)}"
    if key not in lang:
        raise ValueError(f"cannot insert a modifier: {key!r} not in {lang!r}")
    return {k: lang.replace(key, f"{key} {MODIFIERS[k]}") if MODIFIERS[k] else lang for k in keys}


class Runner:
    def __init__(self, args, out):
        self.args, self.out = args, out
        self.backend = Pi0LiberoBackend(args.checkpoint, args.k, args.num_steps)
        self.checked = False

    def decode(self, obs, prompt, Z):
        ctx = self.backend.context(policy_obs(obs, prompt))
        X = self.backend.denoise(ctx, Z)
        return np.stack([self.backend.to_env(x, ctx.state) for x in X]), ctx

    # ------------------------------------------------------------ open loop
    def open_loop(self, env, tdir, prompts):
        a, b = self.args, self.backend
        keys = list(prompts)
        rec = {k: [] for k in ("actions", "z", "front", "wrist", "state", "hand_cm", "quat", "target_cm", "calib",
                               "seed", "t", "phase")}
        for seed in a.open_seed_list:
            t0 = time.monotonic()
            obs = env.call("episode", seed)
            scene = env.call("scene")
            target = scene["objects_of_interest"][0]
            geom = G.object_geometry(env, list(scene["bodies"]))
            calib = G.approach_calib(G.quat_to_mat(obs["robot0_eef_quat"]))
            rng = np.random.default_rng(10_000 + seed)

            def cb(sc):
                if sc.t % a.open_every:
                    return
                o = sc.obs
                Z = b.sample_noise(rng, a.k)
                acts = []
                for k in keys:
                    A, ctx = self.decode(o, prompts[k], Z)
                    acts.append(A)
                po = ctx.obs
                tgt = G.object_boxes(env.call("scene")["bodies"], geom)[target]["center"]
                for name, v in (("actions", np.stack(acts).astype(np.float32)), ("z", Z.astype(np.float16)),
                                ("front", po["observation/image"]), ("wrist", po["observation/wrist_image"]),
                                ("state", po["observation/state"]), ("hand_cm", np.asarray(o["robot0_eef_pos"]) * 100),
                                ("quat", np.asarray(o["robot0_eef_quat"])), ("target_cm", tgt),
                                ("calib", np.array(calib)), ("seed", seed), ("t", sc.t), ("phase", sc.phase)):
                    rec[name].append(v)

            G.run_scripted(env, "top", target, geom, robot_base_xy(env), obs0=obs, callback=cb, stop_before_close=True)
            n = sum(1 for s in rec["seed"] if s == seed)
            print(f"[p1-open] {tdir.name} seed={seed}: {n} states x {len(keys)} prompts x {a.k} noises "
                  f"{time.monotonic() - t0:.0f}s", flush=True)
        np.savez_compressed(tdir / "open.npz", prompt_keys=np.array(keys), prompts=np.array([prompts[k] for k in keys]),
                            **{k: np.stack(v) for k, v in rec.items()})

    # ------------------------------------------------------------ closed loop
    def closed_loop(self, env, tdir, prompts):
        a, b = self.args, self.backend
        log = open(tdir / "closed.jsonl", "a")
        for key in a.closed_keys:
            for i, seed in enumerate(a.closed_seed_list):
                t0 = time.monotonic()
                obs = env.call("episode", seed)
                scene = env.call("scene")
                target = scene["objects_of_interest"][0]
                names = list(scene["bodies"])
                geom = G.object_geometry(env, names)
                items = [k for k in names if not any(c in k for c in CONTAINERS)]
                calib = G.approach_calib(G.quat_to_mat(obs["robot0_eef_quat"]))
                start = G.object_boxes(scene["bodies"], geom)
                rng = np.random.default_rng(seed)               # same noise stream for every prompt
                snaps = [(0, scene["bodies"])]
                rows, grips, chunks, replan, tgt, frames = [], [], [], [], [], []
                t, lifted = 0, None
                while t < a.max_t and lifted is None:
                    Z = b.sample_noise(rng, a.k)
                    A, _ = self.decode(obs, prompts[key], Z)
                    replan.append(np.concatenate([obs["robot0_eef_pos"], obs["robot0_eef_quat"]]))
                    tgt.append(G.object_boxes(snaps[-1][1], geom)[target]["center"])
                    chunks.append(A[:, :E_KEEP].astype(np.float32))
                    n = min(a.exec_steps, a.max_t - t)
                    obs, images, traj = execute_traj(env, A[0, :n], i < a.gifs)
                    frames.extend(images[::2])
                    rows.append(traj)
                    grips.append(A[0, :n, 6])
                    t += n
                    bodies = env.call("scene")["bodies"]
                    snaps.append((t, bodies))
                    now = G.object_boxes(bodies, geom)
                    up = [k for k in items if now[k]["center"][2] - start[k]["center"][2] > 5]
                    if up:
                        lifted = max(up, key=lambda k: now[k]["center"][2] - start[k]["center"][2])
                rows, grips = np.concatenate(rows), np.concatenate(grips)
                times = np.array([s[0] for s in snaps])

                def boxes_at(tt):
                    j = int(np.searchsorted(times, tt, side="right")) - 1
                    return G.object_boxes(snaps[max(j, 0)][1], geom)

                cls = G.classify(rows, grips, boxes_at, calib)
                r = dict(prompt_key=key, prompt=prompts[key], seed=seed, target=target, lifted=lifted or "none",
                         steps=t, classify=cls, seconds=time.monotonic() - t0)
                log.write(json.dumps(r) + "\n")
                log.flush()
                np.savez_compressed(tdir / f"closed_{key}_ep{seed}.npz", rows=rows, grips=grips,
                                    chunks=np.stack(chunks), replan_state=np.stack(replan), target_cm=np.stack(tgt),
                                    snap_t=times, snap_pos=np.array([[s[1][k] for k in names] for s in snaps]),
                                    names=np.array(names), calib=np.array(calib))
                if frames:
                    _write_video(str(tdir / f"closed_{key}_ep{seed}_{cls['label']}_{noun(lifted) if lifted else 'none'}.gif"
                                     .replace(" ", "-")), [frames], fps=10)
                tilt = "-" if cls["tilt_deg"] is None else f"{cls['tilt_deg']:.0f}"
                print(f"[p1-closed] {tdir.name} {key} seed={seed}: lifted={lifted} grasp={cls['label']} tilt={tilt} "
                      f"t={t} {r['seconds']:.0f}s", flush=True)

    def run(self):
        a = self.args
        for suite, task_id in a.task_list:
            a.suite, a.task_id = suite, task_id
            tdir = self.out / f"{suite}_{task_id}"
            tdir.mkdir(exist_ok=True)
            env = Simulator(a, tdir)
            try:
                obs = env.call("episode", a.open_seed_list[0])
                lang = env.info["language"]
                if not self.checked:
                    self.backend.check_sampler(self.backend.context(policy_obs(obs, lang)))
                    self.checked = True
                target = env.call("scene")["objects_of_interest"][0]
                prompts = make_prompts(lang, target, a.prompt_keys)
                closed = {k: p for k, p in make_prompts(lang, target, a.closed_keys).items()}
                (tdir / "task.json").write_text(json.dumps(dict(suite=suite, task_id=task_id, language=lang,
                                                                target=target, prompts=prompts), indent=2) + "\n")
                if not a.skip_open:
                    self.open_loop(env, tdir, prompts)
                if not a.skip_closed:
                    self.closed_loop(env, tdir, closed)
            finally:
                env.close()
            md, _ = analyze_prompt.report([self.out])
            (self.out / "summary.md").write_text("\n".join(md) + "\n")


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    runner = Runner(args, out)
    (out / "meta.json").write_text(json.dumps(dict(model=runner.backend.config_name, H=runner.backend.H,
                                                   args={k: v for k, v in vars(args).items()
                                                         if isinstance(v, (str, int, float, bool, list))}),
                                              indent=2, default=str) + "\n")
    runner.run()
    md, summary = analyze_prompt.report([out])
    (out / "summary.md").write_text("\n".join(md) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
