"""oracle_selection: oracle noise selection on pi0-LIBERO (closed loop). See DESIGN.md.

W simulator workers run the same episode. Every committed chunk is executed by all of them, so they stay in the same
state (checked after every commit); between commits each worker tries one candidate (its chunk, then pi0 alone for L
steps with a continuation noise shared by all candidates) from its own local snapshot. Decoding is batched: up to W
different observations in one pi0 call.

Arms
  pass8         W independent pi0-alone episodes per initial state (noise stream s on worker s); stream 0 = `pi0`
  oracle_noise  K plain N(0, I) candidates, look-ahead L, ground-truth score
  oracle_resid  candidate 0 = pi0's chunk from noise 0; 1..K-1 = that chunk + a random residual matched in spread
  greedy_noise  oracle_noise with L = 0
  oracle_k1     K = 1, L = 0 (sanity: must reproduce pass8 stream 0)

    launch experiments.planner_steering.oracle_selection.run_oracle --out runs/planner_steering/oracle_selection/full --task-ids 46,58 --episodes 10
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
from rid.sim_pool import SYNC_TOL, Decoder, Pool, start_episode, typ

ARMS = ("pass8", "oracle_noise", "oracle_resid", "greedy_noise", "oracle_k1")
SEG = 8
HOLD_CM, LIFT_CM = 6.0, 3.0            # truncated_noise "holding"
ABOVE_CM = 3.0                         # approach target: object + 3 cm up
KNOCK_FREE_CM, KNOCK_W = 1.0, 5.0


class Scene:
    """Ground truth for one episode: object of interest, container, their start positions."""

    def __init__(self, s):
        self.o, self.c = s["objects_of_interest"][0], s["objects_of_interest"][1]
        b = s["bodies"]
        self.o0 = np.asarray(b[self.o]) * 100
        self.c0 = np.asarray(b[self.c]) * 100

    def read(self, s, obs):
        b = s["bodies"]
        obj, cont = np.asarray(b[self.o]) * 100, np.asarray(b[self.c]) * 100
        hand = np.asarray(obs["robot0_eef_pos"]) * 100
        holding = bool(np.linalg.norm(obj - hand) < HOLD_CM and obj[2] - self.o0[2] > LIFT_CM)
        return dict(hand=hand, obj=obj, cont=cont, holding=holding)

    def score(self, g, success_step):
        if success_step is not None:
            return 1000.0 - success_step
        if g["holding"]:
            return 100.0 - float(np.linalg.norm((g["obj"] - g["cont"])[:2]))
        knock = max(0.0, float(np.linalg.norm((g["obj"] - self.o0)[:2])) - KNOCK_FREE_CM)
        return -float(np.linalg.norm(g["hand"] - (g["obj"] + [0, 0, ABOVE_CM]))) - KNOCK_W * knock


def rec(g):
    return dict(hand=g["hand"].round(2).tolist(), obj=g["obj"].round(2).tolist(), cont=g["cont"].round(2).tolist(),
                holding=g["holding"])


def run_pass(pool, dec, backend, args, seed, frames):
    """W pi0-alone episodes in parallel, noise stream s = default_rng(1000 * seed + s)."""
    W = len(pool.sims)
    obs = start_episode(pool, seed)
    scene = Scene(pool.sims[0].call("scene"))
    rngs = [np.random.default_rng(1000 * seed + s) for s in range(W)]
    done = [None] * W
    first_hold = [None] * W
    recs = [[] for _ in range(W)]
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
        scenes = pool.call("scene", [() if p is not None else None for p in per])
        succ = pool.call("success", [() if p is not None else None for p in per])
        t += n
        for s in act:
            obs[s] = res[s][0]
            if s == 0 and frames is not None:
                frames.extend(res[s][1][::args.gif_stride])
            g = scene.read(scenes[s], obs[s])
            if g["holding"] and first_hold[s] is None:
                first_hold[s] = t
            recs[s].append(dict(t=t, **rec(g)))
            if succ[s]:
                done[s] = t
    return [dict(arm="pass8", stream=s, seed=seed, success=done[s] is not None, steps=done[s] or t,
                 first_hold=first_hold[s], typ_mean=float(np.mean(typs[s])), o0=scene.o0.tolist(),
                 c0=scene.c0.tolist(), chunks=recs[s]) for s in range(W)]


def residual_candidates(A, K, n, rng):
    """Candidate 0 = A[0]; 1..K-1 = A[0] + constant xyz offset ~ N(0, diag(s^2)), s = per-axis sd of the noise
    candidates' mean per-step xyz action over the executed rows; gripper flipped with the noise candidates' rate."""
    m = A[:, :n, :3].mean(1)
    s = m.std(0)
    g = np.sign(A[:, :n, 6].mean(1))
    q = float(np.mean(g != g[0]))
    C = np.repeat(A[:1], K, 0).copy()
    for j in range(1, K):
        C[j, :, :3] = np.clip(C[j, :, :3] + rng.normal(0, s)[None], -1, 1)
        if rng.random() < q:
            C[j, :n, 6] = -g[0] if g[0] != 0 else 1.0
    return C, dict(resid_sd=s.round(4).tolist(), flip_rate=q)


def run_oracle(pool, dec, backend, args, seed, arm, frames):
    W = len(pool.sims)
    K, L = {"oracle_noise": (args.K, args.L), "oracle_resid": (args.K, args.L),
            "greedy_noise": (args.K, 0), "oracle_k1": (1, 0)}[arm]
    assert K <= W
    obs = start_episode(pool, seed)
    scene = Scene(pool.sims[0].call("scene"))
    rng0 = np.random.default_rng(1000 * seed)           # = pass8 stream 0
    rng_x = np.random.default_rng(1000 * seed + 777)    # extra candidates
    rng_c = np.random.default_rng(1000 * seed + 999)    # shared continuation noise
    rng_r = np.random.default_rng(1000 * seed + 555)    # residuals
    t, success, first_hold = 0, False, None
    chunks, typs = [], []
    while t < args.max_t and not success:
        n = min(SEG, args.max_t - t)
        Z = backend.sample_noise(rng0, 1)
        if K > 1:
            Z = np.concatenate([Z, backend.sample_noise(rng_x, K - 1)])
        A = dec([obs[0]] * K, Z)
        info = {}
        if arm == "oracle_resid":
            A, info = residual_candidates(A, K, n, rng_r)
        best, scores = 0, None
        if K > 1 or L > 0:
            sid = pool.call("snapshot", [()] * K + [None] * (W - K))
            res = pool.call("execute_traj", [(A[k][:n], False) for k in range(K)] + [None] * (W - K))
            ob = [r[0] if r is not None else None for r in res]
            succ = pool.call("success", [()] * K + [None] * (W - K))
            stop = [n if succ[k] else None for k in range(K)]
            Zc = backend.sample_noise(rng_c, max(1, L // SEG))
            for c in range(L // SEG):
                act = [k for k in range(K) if stop[k] is None]
                if not act:
                    break
                Ac = dec([ob[k] for k in act], [Zc[c]] * len(act))
                per = [None] * W
                for i, k in enumerate(act):
                    per[k] = (Ac[i][:SEG], False)
                res = pool.call("execute_traj", per)
                succ = pool.call("success", [() if p is not None else None for p in per])
                for k in act:
                    ob[k] = res[k][0]
                    if succ[k]:
                        stop[k] = n + SEG * (c + 1)
            sc = pool.call("scene", [()] * K + [None] * (W - K))
            scores = [scene.score(scene.read(sc[k], ob[k]), stop[k]) for k in range(K)]
            best = int(np.argmax(scores))                 # ties -> lowest index (candidate 0 = pi0's own draw)
            pool.call("restore", [(sid[k],) for k in range(K)] + [None] * (W - K))
            pool.call("release", [(sid[k],) for k in range(K)] + [None] * (W - K))
        res = pool.call("execute_traj", [(A[best][:n], w == 0 and frames is not None) for w in range(W)])
        obs = [r[0] for r in res]
        sync = max(float(np.max(np.abs(o["robot0_eef_pos"] - obs[0]["robot0_eef_pos"]))) for o in obs)
        if sync > SYNC_TOL:
            raise RuntimeError(f"workers diverged after commit at t={t}: {sync:.3g} m")
        if frames is not None:
            frames.extend(res[0][1][::args.gif_stride])
        t += n
        success = bool(pool.sims[0].call("success"))
        g = scene.read(pool.sims[0].call("scene"), obs[0])
        if g["holding"] and first_hold is None:
            first_hold = t
        zb = Z[best] if arm != "oracle_resid" else Z[0]
        typs.append(typ(zb))
        chunks.append(dict(t=t, **rec(g), chosen=best, sync=sync, typ=typ(zb),
                           scores=None if scores is None else np.round(scores, 3).tolist(), **info))
    return [dict(arm=arm, stream=0, seed=seed, success=success, steps=t, first_hold=first_hold, K=K, L=L,
                 typ_mean=float(np.mean(typs)), o0=scene.o0.tolist(), c0=scene.c0.tolist(), chunks=chunks)]


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sim-python", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--suite", default="libero_90")
    p.add_argument("--task-ids", default="46,58")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--max-t", type=int, default=400)
    p.add_argument("--arms", default="pass8,oracle_noise,oracle_resid,greedy_noise")
    p.add_argument("--greedy-tasks", default="46", help="tasks on which greedy_noise runs")
    p.add_argument("--workers", type=int, default=8, help="= pass8 streams = max K = decode batch")
    p.add_argument("--K", type=int, default=8)
    p.add_argument("--L", type=int, default=24, help="look-ahead steps after the candidate chunk (multiple of 8)")
    p.add_argument("--num-steps", type=int, default=10)
    p.add_argument("--gif-stride", type=int, default=2)
    p.add_argument("--gif-seeds", type=int, default=2, help="GIFs for the first N seeds")
    a = p.parse_args(sys.argv[1:] if argv is None else argv)
    a.task_list = [int(x) for x in a.task_ids.split(",") if x]
    a.arm_list = [x for x in a.arms.split(",") if x]
    a.greedy_list = [int(x) for x in a.greedy_tasks.split(",") if x]
    bad = [x for x in a.arm_list if x not in ARMS]
    if bad or a.K > a.workers or a.L % SEG:
        p.error(f"bad arms {bad} or K > workers or L not a multiple of {SEG}")
    a.task_id = a.task_list[0]
    return a


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise SystemExit(f"{out}/summary.json exists; use a new --out")
    backend = Pi0LiberoBackend(args.checkpoint, args.workers, args.num_steps)
    print(f"[oracle_selection] arms={args.arm_list} K={args.K} L={args.L} workers={args.workers} tasks={args.task_list}", flush=True)
    for task in args.task_list:
        args.task_id = task
        tdir = out / f"{args.suite}_{task}"
        tdir.mkdir(exist_ok=True)
        done = set()
        if (tdir / "episodes.jsonl").exists():
            for line in open(tdir / "episodes.jsonl"):
                r = json.loads(line)
                done.add((r["arm"], r["seed"]))
        pool = Pool(args, tdir, args.workers)
        try:
            lang = pool.info["language"]
            dec = Decoder(backend, lang)
            obs = start_episode(pool, args.seed)
            ver = pool.all("verify")
            print(f"[oracle_selection] task={task} '{lang}': branch replay error max {max(ver):.3g}", flush=True)
            ctx = backend.context(policy_obs(obs[0], lang))
            backend.check_sampler(ctx)
            z = backend.sample_noise(np.random.default_rng(0), 1)
            a1, a2 = dec([obs[0]], z), dec([obs[0]], z)
            a3 = backend.to_env(backend.denoise(ctx, z)[0], ctx.state)
            check = dict(determinism=float(np.max(np.abs(a1 - a2))), batched_vs_single=float(np.max(np.abs(a1[0] - a3))),
                         replay=float(max(ver)))
            print(f"[oracle_selection] sanity: same noise twice {check['determinism']:.3g}, batched decoder vs backend "
                  f"{check['batched_vs_single']:.3g}", flush=True)
            (tdir / "sanity.json").write_text(json.dumps(check))
            for ep in range(args.episodes):              # seed-major: partial runs stay balanced across arms
                seed = args.seed + ep
                for arm in args.arm_list:
                    if (arm, seed) in done or (arm == "greedy_noise" and task not in args.greedy_list):
                        continue
                    t0 = time.monotonic()
                    frames = [] if ep < args.gif_seeds else None
                    if arm == "pass8":
                        rows = run_pass(pool, dec, backend, args, seed, frames)
                    else:
                        rows = run_oracle(pool, dec, backend, args, seed, arm, frames)
                    el = time.monotonic() - t0
                    with open(tdir / "episodes.jsonl", "a") as f:
                        for r in rows:
                            r.update(task=task, elapsed_s=el)
                            f.write(json.dumps(r) + "\n")
                    if frames:
                        ok = "ok" if rows[0]["success"] else "fail"
                        _write_video(str(tdir / f"{arm}_ep{seed}_{ok}.gif"), [frames], fps=10)
                    wins = sum(r["success"] for r in rows)
                    print(f"[oracle_selection] task={task} arm={arm} seed={seed}: success={wins}/{len(rows)} "
                          f"steps={rows[0]['steps']} first_hold={rows[0]['first_hold']} "
                          f"typ={rows[0]['typ_mean']:.3f} {el:.0f}s", flush=True)
        finally:
            pool.close()
    print("===== oracle_selection collect wrote", out, flush=True)


if __name__ == "__main__":
    main()
