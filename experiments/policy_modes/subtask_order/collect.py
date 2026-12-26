"""subtask_order step 0: which object does pi0 (or pi0.5) pick first on order-free libero_10 tasks? See DESIGN.md.

8 simulator workers run the same initial state with 8 noise streams (pi0 alone, re-planning every 8 steps, one batched
decode per chunk; the oracle_selection `pass8` machinery). Per chunk and stream: hand and every movable object position.

    launch experiments.policy_modes.subtask_order.collect --out runs/policy_modes/subtask_order/order/pi0 --task-ids 0,1,7,8,4,6 --episodes 20
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from rid.pi0_libero import Pi0LiberoBackend
from rid.probe import policy_obs
from rid.recording import _write_video
from rid.sim_pool import Decoder, Pool, start_episode, typ

SEG = 8
FIXTURES = ("basket", "plate", "flat_stove")
LIFT_CM = 3.0
APPROACH_CM = 5.0


def movable(scene):
    return [o for o in scene["objects_of_interest"] if not o.startswith(FIXTURES)]


def positions(scene, names):
    return {n: (np.asarray(scene["bodies"][n]) * 100).round(2).tolist() for n in names}


def run_streams(pool, dec, backend, args, seed, frames):
    W = len(pool.sims)
    obs = start_episode(pool, seed)
    s0 = pool.sims[0].call("scene")
    names = movable(s0)
    start = positions(s0, names)
    rngs = [np.random.default_rng(1000 * seed + s) for s in range(W)]
    done = [None] * W
    chunks = [[] for _ in range(W)]
    typs = [[] for _ in range(W)]
    t = 0
    while t < args.max_t and any(d is None for d in done):
        act = [s for s in range(W) if done[s] is None]
        Z = [backend.sample_noise(rngs[s], 1)[0] for s in act]
        A = dec([obs[s] for s in act], Z)
        n = min(SEG, args.max_t - t)
        per = [None] * W
        for i, s in enumerate(act):
            per[s] = (A[i][:n], s == 0 and frames is not None)
            typs[s].append(typ(Z[i]))
        res = pool.call("execute_traj", per)
        ask = [() if p is not None else None for p in per]
        scenes = pool.call("scene", ask)
        succ = pool.call("success", ask)
        t += n
        for s in act:
            obs[s] = res[s][0]
            if s == 0 and frames is not None:
                frames.extend(res[s][1][::args.gif_stride])
            chunks[s].append(dict(t=t, hand=(np.asarray(obs[s]["robot0_eef_pos"]) * 100).round(2).tolist(),
                                  objs=positions(scenes[s], names)))
            if succ[s]:
                done[s] = t
    out = []
    for s in range(W):
        first_lift, lifts, first_appr = None, [], None
        for c in chunks[s]:
            hand = np.asarray(c["hand"])
            for nme in names:
                p, p0 = np.asarray(c["objs"][nme]), np.asarray(start[nme])
                if p[2] - p0[2] > LIFT_CM and nme not in lifts:
                    lifts.append(nme)
                if first_appr is None and np.linalg.norm((hand - p)[:2]) < APPROACH_CM and hand[2] > p[2]:
                    first_appr = nme
            if first_lift is None and lifts:
                first_lift = lifts[0]
        out.append(dict(seed=seed, stream=s, success=done[s] is not None, steps=done[s] or t, objects=names,
                        start=start, first_lift=first_lift, lift_order=lifts, first_approach=first_appr,
                        typ_mean=float(np.mean(typs[s])), chunks=chunks[s]))
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sim-python", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--suite", default="libero_10")
    p.add_argument("--task-ids", default="0,1,7,8,4,6")
    p.add_argument("--episodes", type=int, default=20, help="initial states (seeds seed..seed+episodes-1)")
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--max-t", type=int, default=520)
    p.add_argument("--workers", type=int, default=8, help="noise streams per initial state = decode batch")
    p.add_argument("--num-steps", type=int, default=10)
    p.add_argument("--gif-stride", type=int, default=2)
    p.add_argument("--gif-seeds", type=int, default=1)
    a = p.parse_args(sys.argv[1:] if argv is None else argv)
    a.task_list = [int(x) for x in a.task_ids.split(",") if x]
    a.task_id = a.task_list[0]
    return a


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise SystemExit(f"{out}/summary.json exists; use a new --out")
    backend = Pi0LiberoBackend(args.checkpoint, args.workers, args.num_steps)
    print(f"[subtask_order] model={backend.config_name} tasks={args.task_list} states={args.episodes} streams={args.workers} "
          f"max_t={args.max_t}", flush=True)
    for task in args.task_list:
        args.task_id = task
        tdir = out / f"{args.suite}_{task}"
        tdir.mkdir(exist_ok=True)
        done = set()
        if (tdir / "episodes.jsonl").exists():
            done = {json.loads(x)["seed"] for x in open(tdir / "episodes.jsonl")}
        pool = Pool(args, tdir, args.workers)
        try:
            lang = pool.info["language"]
            dec = Decoder(backend, lang)
            obs = start_episode(pool, args.seed)
            ctx = backend.context(policy_obs(obs[0], lang))
            backend.check_sampler(ctx)
            z = backend.sample_noise(np.random.default_rng(0), 1)
            a1, a2 = dec([obs[0]], z), dec([obs[0]], z)
            a3 = backend.to_env(backend.denoise(ctx, z)[0], ctx.state)
            check = dict(determinism=float(np.max(np.abs(a1 - a2))), batched_vs_single=float(np.max(np.abs(a1[0] - a3))),
                         objects=movable(pool.sims[0].call("scene")), language=lang)
            print(f"[subtask_order] task={task} '{lang}' objects={check['objects']}: same noise twice {check['determinism']:.3g}, "
                  f"batched decoder vs backend {check['batched_vs_single']:.3g}", flush=True)
            (tdir / "sanity.json").write_text(json.dumps(check))
            for ep in range(args.episodes):
                seed = args.seed + ep
                if seed in done:
                    continue
                t0 = time.monotonic()
                frames = [] if ep < args.gif_seeds else None
                rows = run_streams(pool, dec, backend, args, seed, frames)
                el = time.monotonic() - t0
                with open(tdir / "episodes.jsonl", "a") as f:
                    for r in rows:
                        r.update(task=task, language=lang, model=backend.config_name, elapsed_s=el)
                        f.write(json.dumps(r) + "\n")
                if frames:
                    _write_video(str(tdir / f"stream0_ep{seed}_{'ok' if rows[0]['success'] else 'fail'}.gif"),
                                 [frames], fps=10)
                firsts = [r["first_lift"] or "-" for r in rows]
                print(f"[subtask_order] task={task} seed={seed}: success={sum(r['success'] for r in rows)}/{len(rows)} "
                      f"first lift={firsts} {el:.0f}s", flush=True)
        finally:
            pool.close()
    print("===== subtask_order collect wrote", out, flush=True)


if __name__ == "__main__":
    main()
