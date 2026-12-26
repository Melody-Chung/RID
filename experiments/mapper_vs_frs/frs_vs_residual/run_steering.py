"""frs_vs_residual stage 0/1 (closed loop, pi0.5-LIBERO): oracle direction commands entering the policy as FRS, a shrunk
residual (blend), the raw reference (direct), or a hybrid. See DESIGN.md.

W simulator workers run W seeds of one (task, arm) in parallel; decoding / inversion is batched over workers.
Arms
  base    policy alone (stage 0 uses only this arm)
  calib   policy alone, but on every commanded chunk also computes r and FRS(r) open loop (logs the shrink factor)
  direct  execute the reference chunk r
  frs     execute decode(reverse_euler_invert(r))
  blend   a0 + lam * (r - a0) on dims 0-2
  hybrid  blend while the hand is > HYBRID_CM from the target, frs within
  frs_paper  FRS as in the paper's LIBERO setup: reference = commanded translation, rotation 0, gripper 0, padding 0;
             invert, average the noise over the chunk rows, decode (DESIGN amendment 3)
  map     noise mapper (vlm_planner closed-loop solve): own fresh noise + a push on noise dims 0-2 solved so the executed
          translation offset matches the one `direct` asks for
  map_lam same, toward lam x that offset (the strength FRS reaches, DESIGN amendment 3)
Resumable: (arm, seed) already in episodes.jsonl are skipped.

    launch experiments.mapper_vs_frs.frs_vs_residual.run_steering --checkpoint .local/models/pi05-libero \
        --out runs/mapper_vs_frs/frs_vs_residual/stage0 --task-ids 46,58 --episodes 10 --arms base
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from rid.pi0_libero import Pi0LiberoBackend
from rid.probe import Simulator, policy_obs, receive, send
from rid.recording import _write_video
from rid.mapper import calibrate

ARMS = ("base", "calib", "direct", "frs", "blend", "hybrid", "frs_paper", "map", "map_lam")
MAP_ITERS, MAP_MAX_PUSH, MAP_G0 = 4, 8.0, 0.3
HOLD_CM, LIFT_CM = 12.0, 3.0              # loose radius: mugs / pans are grasped by the handle
OBJ_DZ, CONT_DZ = 8.0, 16.0                  # hover above the object; the policy grasps (FRS "defer")
ARRIVE = {"obj": (3.0, 3.0), "cont": (3.0, 4.0)}       # (horizontal, vertical) cm
RESUME_CM = 10.0
FREE_LIMIT = 48                                      # steps of deferral before the target is re-issued
MAX_CALLS = 6
DEADBAND_CM = 1.0
FINE_CM = 5.0
HYBRID_CM = 8.0
KNOCK_CM = 2.0
PROBE = "rid/assets/pi0_libero_mapper.json"


def typ(z, dims=7):
    return float((np.asarray(z)[..., :dims] ** 2).mean())


class Pool:
    def __init__(self, args, out, n):
        self.sims = []
        for i in range(n):
            d = out / f"w{i}"
            d.mkdir(parents=True, exist_ok=True)
            self.sims.append(Simulator(args, d))
        self.info = self.sims[0].info

    def call(self, command, per_worker):
        for s, a in zip(self.sims, per_worker):
            if a is not None:
                send(s.proc.stdin, (command, tuple(a)))
        out = []
        for s, a in zip(self.sims, per_worker):
            if a is None:
                out.append(None)
                continue
            ok, r = receive(s.proc.stdout)
            if not ok:
                raise RuntimeError(f"Simulator failed ({command}):\n{r}")
            out.append(r)
        return out

    def close(self):
        for s in self.sims:
            s.close()


class Batch:
    """One batched observation (padded to backend.batch) on which denoise / invert can be run."""

    def __init__(self, b, obs_list, language):
        jnp, tree = b._jnp, b._jax.tree
        self.b, self.n = b, len(obs_list)
        self.pobs = [policy_obs(o, language) for o in obs_list]
        pad = self.pobs + [self.pobs[-1]] * (b.batch - self.n)
        procs = [b.agent_dp._input_transform(tree.map(lambda x: x, p)) for p in pad]
        inputs = tree.map(lambda *xs: jnp.stack([jnp.asarray(x) for x in xs]), *procs)
        self.rep = b._model_mod.Observation.from_dict(inputs)
        self.states = [p["observation/state"] for p in self.pobs]

    def run(self, mode, X):
        b = self.b
        X = np.asarray(X, np.float32)
        Xp = np.concatenate([X, np.repeat(X[-1:], b.batch - self.n, 0)]) if self.n < b.batch else X
        return np.array(b._fns[mode](b.inverter._state, self.rep, b._jnp.asarray(Xp)), np.float32)[:self.n].copy()

    def env(self, X):
        return np.stack([self.b.to_env(X[i], self.states[i]) for i in range(self.n)])

    def internal(self, A, X_like):
        """env chunks -> internal (H, D), non-action dims kept from X_like (FlowDAgger 'keep_base' padding)."""
        X = np.array(X_like, np.float32, copy=True)
        for i in range(self.n):
            xi = self.b.to_internal(A[i], self.states[i])
            X[i, :, :xi.shape[1]] = xi
        return X


class Ep:
    """Bookkeeping of one episode on one worker."""

    def __init__(self, seed, scene, commander):
        self.seed, self.rng = seed, np.random.default_rng(1000 * seed + 17)   # same noise stream for every arm
        interest = scene["objects_of_interest"]
        self.o, self.c = interest[0], (interest[1] if len(interest) > 1 else None)
        b = scene["bodies"]
        self.o0 = np.asarray(b[self.o]) * 100
        self.c0 = np.asarray(b[self.c]) * 100 if self.c else None
        self.commander = commander
        self.phase, self.target, self.steering, self.free, self.calls = "obj", None, True, 0, 0
        self.t, self.done, self.first_hold, self.knocked = 0, None, None, False
        self.chunks, self.typs, self.steered = [], [], 0

    def geom(self, scene, obs):
        b = scene["bodies"]
        obj = np.asarray(b[self.o]) * 100
        cont = np.asarray(b[self.c]) * 100 if self.c else None
        hand = np.asarray(obs["robot0_eef_pos"]) * 100
        holding = bool(np.linalg.norm(obj - hand) < HOLD_CM and obj[2] - self.o0[2] > LIFT_CM)
        return hand, obj, cont, holding

    def new_target(self, obj, cont):
        self.calls += 1
        if self.phase == "obj" or cont is None:
            return obj + [0, 0, OBJ_DZ]
        return cont + [0, 0, CONT_DZ]

    def update(self, scene, obs, exec_n):
        """truncated_noise commander logic. Returns the target to steer toward this chunk, or None (defer)."""
        hand, obj, cont, holding = self.geom(scene, obs)
        if holding and self.first_hold is None:
            self.first_hold = self.t
        if self.first_hold is None and np.linalg.norm((obj - self.o0)[:2]) > KNOCK_CM:
            self.knocked = True
        if not self.commander:
            return None, hand
        if self.target is None:
            self.target = self.new_target(obj, cont)
        if self.phase == "obj" and holding:
            self.phase, self.steering, self.free = "cont", True, 0
            if self.calls < MAX_CALLS:
                self.target = self.new_target(obj, cont)
        elif self.phase == "cont" and not holding:
            self.phase, self.steering, self.free = "obj", True, 0
            if self.calls < MAX_CALLS:
                self.target = self.new_target(obj, cont)
        dxy, dz = np.linalg.norm((hand - self.target)[:2]), abs(hand[2] - self.target[2])
        hx, hz = ARRIVE[self.phase]
        if self.steering and dxy < hx and dz < hz:
            self.steering, self.free = False, 0
        elif not self.steering and np.linalg.norm(hand - self.target) > RESUME_CM:
            self.steering = True
        if not self.steering:
            self.free += exec_n
            if self.free > FREE_LIMIT and self.calls < MAX_CALLS:
                self.target, self.steering, self.free = self.new_target(obj, cont), True, 0
        return (self.target if self.steering else None), hand


def command(hand, target, calib):
    """FRS-style command: per-axis sign in {-1, 0, 1} (deadband) and coarse / fine speed -> env units per step (3,)."""
    delta = target - hand
    speed = FINE_SPEED if np.linalg.norm(delta) < FINE_CM else COARSE_SPEED
    u = np.zeros(3, np.float32)
    for d, a in enumerate("xyz"):
        if abs(delta[d]) > DEADBAND_CM:
            s = 1.0 if delta[d] > 0 else -1.0
            u[d] = s * speed / calib["axes"][("+" if s > 0 else "-") + a]["unit_per_step"]
    return np.clip(u, -1, 1), delta


COARSE_SPEED, FINE_SPEED = 0.8, 0.3      # cm / step


def shrink(a, a0, r, n):
    """((a - a0) . u) / |r - a0| over the executed rows, translation only; u = unit direction of (r - a0)."""
    want = (r - a0)[:n, :3].mean(0)
    m = np.linalg.norm(want)
    if m < 1e-4:
        return None
    return float(((a - a0)[:n, :3].mean(0) @ want) / m ** 2)


def frs_paper(bt, R, Z):
    """FRS App. C/D: reference = R's translation, rotation 0, gripper 0, padding 0; reverse Euler; noise dims 0-6
    averaged over the chunk rows; padding noise = Z's fresh N(0, I). Returns (actions env, executed noise)."""
    RP = np.zeros_like(R)
    RP[:, :, :3] = R[:, :, :3]
    XP = bt.internal(RP, np.zeros_like(Z))
    ZP = bt.run("euler_reverse", XP)
    ZP[:, :, :7] = ZP[:, :, :7].mean(1, keepdims=True)
    ZP[:, :, 7:] = Z[:, :, 7:]
    return bt.env(bt.run("denoise", ZP)), ZP


def map_solve(bt, Z, A0, want, n, iters=MAP_ITERS):
    """Noise mapper, batched: push p (k, 3) added to Z's dims 0-2 on every row. Per axis secant on the executed rows'
    mean translation offset (env units) toward `want` (k, 3). Returns (actions, executed noise, push, offset)."""
    k = len(Z)
    P, D = np.zeros((k, 3)), np.zeros((k, 3))
    g = np.full((k, 3), MAP_G0)
    best_err = np.full(k, np.inf)
    bA, bZ, bP, bD = A0.copy(), Z.copy(), np.zeros((k, 3)), np.zeros((k, 3))
    for _ in range(iters):
        Pn = np.clip(P + (want - D) / g, -MAP_MAX_PUSH, MAP_MAX_PUSH)
        Zp = Z.copy()
        Zp[:, :, :3] += Pn[:, None, :].astype(np.float32)
        A = bt.env(bt.run("denoise", Zp))
        Dn = (A[:, :n, :3] - A0[:, :n, :3]).mean(1)
        dp, dd = Pn - P, Dn - D
        ok = np.abs(dp) > 1e-3
        gn = np.where(ok, dd / np.where(ok, dp, 1.0), g)
        g = np.where(np.abs(gn) > 0.02, gn, g)
        P, D = Pn, Dn
        err = np.linalg.norm(Dn - want, axis=1)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        bA[better], bZ[better], bP[better], bD[better] = A[better], Zp[better], Pn[better], Dn[better]
    return bA, bZ, bP, bD


def run_group(pool, backend, args, lang, seeds, arm, gif):
    """Run len(seeds) <= W episodes of one arm in parallel."""
    W = len(pool.sims)
    per = [(s,) for s in seeds] + [None] * (W - len(seeds))
    obs = pool.call("episode", per)
    scenes = pool.call("scene", [() if p else None for p in per])
    commander = arm != "base"
    eps = [Ep(seeds[i], scenes[i], commander) for i in range(len(seeds))]
    frames = []
    lam = args.lam
    while True:
        act = [i for i, e in enumerate(eps) if e.done is None and e.t < args.max_t]
        if not act:
            break
        n = min(args.exec, args.max_t - eps[act[0]].t)
        bt = Batch(backend, [obs[i] for i in act], lang)
        Z = np.stack([eps[i].rng.standard_normal((backend.H, backend.internal_dim)).astype(np.float32) for i in act])
        X0 = bt.run("denoise", Z)
        A0 = bt.env(X0)
        A = A0.copy()
        info = [dict() for _ in act]
        tgt = []
        for k, i in enumerate(act):
            target, hand = eps[i].update(scenes[i], obs[i], n)
            tgt.append((target, hand))
        steer = [k for k, (target, _) in enumerate(tgt) if target is not None]
        R = A0.copy()
        for k in steer:
            u, delta = command(tgt[k][1], tgt[k][0], args.calib)
            R[k, :, :3] = u[None]
            info[k].update(steer=True, dist=float(np.linalg.norm(delta)), u=u.round(3).tolist())
        need_frs = [k for k in steer if arm in ("frs", "calib") or
                    (arm == "hybrid" and info[k]["dist"] <= HYBRID_CM)]
        if need_frs:
            XR = bt.internal(R, X0)
            ZR = bt.run("euler_reverse", XR)
            ZR[:, :, 7:] = Z[:, :, 7:]                    # padding dims: fresh N(0, I) (FRS App. C)
            AF = bt.env(bt.run("denoise", ZR))
            for k in need_frs:
                info[k]["shrink_frs"] = shrink(AF[k], A0[k], R[k], n)
                info[k]["typ_frs"] = typ(ZR[k])
                info[k]["frs_dgrip"] = float(np.abs(AF[k, :n, 6] - A0[k, :n, 6]).mean())
                info[k]["frs_drot"] = float(np.abs(AF[k, :n, 3:6] - A0[k, :n, 3:6]).mean())
        Zalt = {}
        if steer and arm == "frs_paper":
            AP, ZP = frs_paper(bt, R, Z)
            for k in steer:
                Zalt[k] = ZP[k]
                info[k]["typ_fp"] = typ(ZP[k])
                info[k]["fp_dgrip"] = float(np.abs(AP[k, :n, 6] - A0[k, :n, 6]).mean())
                info[k]["fp_drot"] = float(np.abs(AP[k, :n, 3:6] - A0[k, :n, 3:6]).mean())
        if steer and arm in ("map", "map_lam"):
            want = (R[:, :n, :3] - A0[:, :n, :3]).mean(1) * (lam if arm == "map_lam" else 1.0)
            AM, ZM, PM, DM = map_solve(bt, Z, A0, want, n)
            for k in steer:
                Zalt[k] = ZM[k]
                info[k]["typ_map"] = typ(ZM[k])
                info[k]["map_push"] = PM[k].round(3).tolist()
                info[k]["map_err"] = float(np.linalg.norm(DM[k] - want[k]))
                info[k]["map_dgrip"] = float(np.abs(AM[k, :n, 6] - A0[k, :n, 6]).mean())
                info[k]["map_drot"] = float(np.abs(AM[k, :n, 3:6] - A0[k, :n, 3:6]).mean())
        for k in steer:
            mode = arm if arm != "hybrid" else ("frs" if info[k]["dist"] <= HYBRID_CM else "blend")
            info[k]["mode"] = mode
            if mode == "direct":
                A[k] = R[k]
            elif mode == "frs":
                A[k] = AF[k]
            elif mode == "blend":
                A[k, :, :3] = A0[k, :, :3] + lam * (R[k, :, :3] - A0[k, :, :3])
            elif mode == "frs_paper":
                A[k] = AP[k]
            elif mode in ("map", "map_lam"):
                A[k] = AM[k]
            info[k]["shrink_exec"] = shrink(A[k], A0[k], R[k], n)
        A = np.clip(A, -1, 1)
        exe = [None] * W
        for k, i in enumerate(act):
            exe[i] = (A[k][:n], gif and i == 0)
            z_exec = ZR[k] if (k in need_frs and info[k].get("mode") == "frs") else Zalt.get(k, Z[k])
            eps[i].typs.append(typ(z_exec))
        res = pool.call("execute_traj", exe)
        new_scenes = pool.call("scene", [() if e is not None else None for e in exe])
        succ = pool.call("success", [() if e is not None else None for e in exe])
        for k, i in enumerate(act):
            e = eps[i]
            hand0 = tgt[k][1]
            obs[i], imgs, traj = res[i]
            scenes[i] = new_scenes[i]
            if gif and i == 0:
                frames.extend(imgs[::2])
            hand1 = np.asarray(obs[i]["robot0_eef_pos"]) * 100
            row = dict(t=e.t, hand=hand0.round(2).tolist(), phase=e.phase, **info[k])
            if info[k].get("steer"):
                e.steered += 1
                d = np.asarray(info[k]["u"], np.float64)
                d = d / (np.linalg.norm(d) + 1e-9)
                mv = hand1 - hand0
                row["progress_cm"] = float(mv @ d)
                row["ortho_cm"] = float(np.linalg.norm(mv - (mv @ d) * d))
                row["dz_cm"] = float(mv[2])
                row["cmd_dz"] = float(d[2])
            e.chunks.append(row)
            e.t += n
            if succ[i]:
                e.done = e.t
    rows = []
    for i, e in enumerate(eps):
        _, obj, cont, _ = e.geom(scenes[i], obs[i])
        rows.append(dict(arm=arm, seed=e.seed, success=e.done is not None, steps=e.done or e.t,
                         first_hold=e.first_hold, knocked=e.knocked, calls=e.calls, steered_chunks=e.steered,
                         typ_mean=float(np.mean(e.typs)), obj=e.o, cont=e.c,
                         cont_moved_cm=float(np.linalg.norm(cont - e.c0)) if e.c else None,
                         lam=lam if arm in ("blend", "hybrid", "map_lam") else None, chunks=e.chunks))
    return rows, frames


def sanity(pool, backend, lang, seed):
    """determinism, batched vs single decoding, reconstruction of the policy's own chunk under 10-step reverse Euler."""
    W = len(pool.sims)
    obs = pool.call("episode", [(seed,)] + [None] * (W - 1))[0]
    ctx = backend.context(policy_obs(obs, lang))
    backend.check_sampler(ctx)
    z = backend.sample_noise(np.random.default_rng(0), 1)
    bt = Batch(backend, [obs], lang)
    x1, x2 = bt.run("denoise", z), bt.run("denoise", z)
    a1 = bt.env(x1)
    a3 = backend.to_env(backend.denoise(ctx, z)[0], ctx.state)
    zr = bt.run("euler_reverse", bt.internal(a1, x1))
    zr[:, :, 7:] = z[:, :, 7:]
    ar = bt.env(bt.run("denoise", zr))
    rng = np.random.default_rng(1)
    Zs = rng.standard_normal((8, backend.H, backend.internal_dim)).astype(np.float32)
    recon, spread, typs, acts = [], [], [], []
    for j in range(8):
        xj = bt.run("denoise", Zs[j:j + 1])
        aj = bt.env(xj)
        zj = bt.run("euler_reverse", bt.internal(aj, xj))
        zj[:, :, 7:] = Zs[j:j + 1, :, 7:]
        recon.append(float(np.abs(bt.env(bt.run("denoise", zj)) - aj)[0, :, :6].mean()))
        typs.append(typ(zj))
        acts.append(aj[0])
    for j in range(8):
        spread.append(float(np.abs(acts[j] - acts[(j + 1) % 8])[:, :6].mean()))
    # recon / spread: reconstruction error of the policy's own chunk relative to the gap between two noises
    return dict(determinism=float(np.abs(x1 - x2).max()), batched_vs_single=float(np.abs(a1[0] - a3).max()),
                own_chunk_recon_abs=float(np.median(recon)), noise_to_noise_abs=float(np.median(spread)),
                own_chunk_recon_vs_spread=float(np.median(recon) / (np.median(spread) + 1e-9)),
                own_chunk_inverted_typ=float(np.median(typs)), own_chunk_first=float(np.abs(ar - a1)[0, :, :6].mean()))


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sim-python", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--suite", default="libero_90")
    p.add_argument("--task-ids", default="46")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--max-t", type=int, default=400)
    p.add_argument("--exec", type=int, default=5)
    p.add_argument("--arms", default="base")
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--num-steps", type=int, default=10)
    p.add_argument("--lam", type=float, default=None, help="blend factor (default: --calib-json lam)")
    p.add_argument("--calib-json", default=None)
    p.add_argument("--probe", default=PROBE)
    p.add_argument("--gif-seeds", type=int, default=1)
    a = p.parse_args(argv)
    a.task_list = [int(x) for x in a.task_ids.split(",") if x]
    a.task_id = a.task_list[0]
    a.arm_list = [x for x in a.arms.split(",") if x]
    assert all(x in ARMS for x in a.arm_list), a.arm_list
    if a.lam is None and a.calib_json:
        a.lam = float(json.loads(Path(a.calib_json).read_text())["lam"])
    if any(x in ("blend", "hybrid", "map_lam") for x in a.arm_list) and a.lam is None:
        p.error("blend / hybrid / map_lam need --lam or --calib-json")
    return a


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    args.calib = calibrate(args.probe)
    backend = Pi0LiberoBackend(args.checkpoint, args.workers, args.num_steps)
    print(f"[frs_vs_residual] arms={args.arm_list} tasks={args.task_list} episodes={args.episodes} lam={args.lam} "
          f"exec={args.exec} H={backend.H}", flush=True)
    sim_args = argparse.Namespace(**{k: v for k, v in vars(args).items() if k != "calib"})
    for task in args.task_list:
        sim_args.task_id = args.task_id = task
        tdir = out / f"{args.suite}_{task}"
        tdir.mkdir(exist_ok=True)
        done = set()
        if (tdir / "episodes.jsonl").exists():
            for line in open(tdir / "episodes.jsonl"):
                r = json.loads(line)
                done.add((r["arm"], r["seed"]))
        pool = Pool(sim_args, tdir, args.workers)
        try:
            lang = pool.info["language"]
            if not (tdir / "sanity.json").exists():
                chk = sanity(pool, backend, lang, args.seed)
                chk["language"] = lang
                (tdir / "sanity.json").write_text(json.dumps(chk))
                print(f"[frs_vs_residual] task={task} '{lang}' sanity {chk}", flush=True)
            seeds_all = [args.seed + e for e in range(args.episodes)]
            for arm in args.arm_list:
                todo = [s for s in seeds_all if (arm, s) not in done]
                for g in range(0, len(todo), args.workers):
                    seeds = todo[g:g + args.workers]
                    t0 = time.monotonic()
                    gif = args.gif_seeds > 0 and seeds[0] < args.seed + args.gif_seeds
                    rows, frames = run_group(pool, backend, args, lang, seeds, arm, gif)
                    el = time.monotonic() - t0
                    with open(tdir / "episodes.jsonl", "a") as f:
                        for r in rows:
                            r.update(task=task, elapsed_s=el)
                            f.write(json.dumps(r) + "\n")
                    if frames:
                        _write_video(str(tdir / f"{arm}_ep{seeds[0]}_{'ok' if rows[0]['success'] else 'fail'}.gif"),
                                     [frames], fps=10)
                    sh = [c["shrink_frs"] for r in rows for c in r["chunks"] if c.get("shrink_frs") is not None]
                    print(f"[frs_vs_residual] task={task} arm={arm} seeds={seeds[0]}-{seeds[-1]}: "
                          f"success={sum(r['success'] for r in rows)}/{len(rows)} "
                          f"steered={np.mean([r['steered_chunks'] for r in rows]):.0f} "
                          f"typ={np.mean([r['typ_mean'] for r in rows]):.3f}"
                          + (f" shrink_frs={np.median(sh):.2f}" if sh else "") + f" {el:.0f}s", flush=True)
        finally:
            pool.close()
    print("===== frs_vs_residual collect wrote", out, flush=True)


if __name__ == "__main__":
    main()
