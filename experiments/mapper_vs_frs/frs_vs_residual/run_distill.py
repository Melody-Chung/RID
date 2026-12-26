"""frs_vs_residual stage 2 (closed loop, pi0.5-LIBERO): collect FRS rollouts with features, then evaluate learners without a
commander. See DESIGN.md.

Arms
  frs_rec  stage-1 FRS with the oracle commander; records per chunk phi(o), executed noise, a0 and executed action
  base     policy alone
  dsbc     noise policy: z = mu(phi) + s * eps on dims 0-6 (all rows), padding dims N(0, I)
  rbc      residual policy: a0 + mu(phi) on dims 0-5 (gripper left to the policy)
  rbc_tr   residual policy on dims 0-2 only
  DESIGN amendment 3:
  frs_paper_rec  paper-faithful FRS (rot 0, grip 0, chunk-averaged noise) with the oracle commander; records as frs_rec
  map_rec        noise mapper with the oracle commander; also records the solved push (0 on deferred chunks)
  map_lam_rec    same, toward lam x the offset (FRS's strength); the stage-2 source of dsbc_map / rbc_map
  dsbc_paper     z dims 0-6 = (mu(phi) + s * eps7) repeated on every row (FRS's LIBERO DSBC form), padding N(0, I)
  dsbc_map       the chunk's fresh noise + mu(phi) on dims 0-2 (the mapper's form)
  rbc_map        residual policy dims 0-5 trained on map_rec rollouts
--perturb CM: before the policy starts, a scripted move of CM cm in a seed-specific random horizontal direction
(plus 2 cm up), gripper open. Resumable on (arm, seed, perturb).

    launch experiments.mapper_vs_frs.frs_vs_residual.run_distill --checkpoint .local/models/pi05-libero --out runs/mapper_vs_frs/frs_vs_residual/s2data \
        --task-ids 46 --episodes 20 --seed 100 --arms frs_rec
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from rid.pi0_libero import Pi0LiberoBackend
from rid.mapper import calibrate
from rid.recording import _write_video
from experiments.mapper_vs_frs.frs_vs_residual.run_steering import (PROBE, Batch, Ep, Pool, command, frs_paper, map_solve, sanity,
    typ)

ARMS = ("frs_rec", "base", "dsbc", "rbc", "rbc_tr", "frs_paper_rec", "map_rec", "map_lam_rec", "dsbc_paper", "dsbc_map",
        "rbc_map")
LEARNED = ("dsbc", "rbc", "rbc_tr", "dsbc_paper", "dsbc_map", "rbc_map")


def build_features(backend):
    """jitted (state, observation) -> (B, width + 0): masked mean of the final prefix hidden states."""
    import jax
    import jax.numpy as jnp
    from flax import nnx
    from openpi.models import model as model_mod
    from openpi.models.pi0 import make_attn_mask
    graph, state = nnx.split(backend.raw_model)

    def run(state, observation):
        policy = nnx.merge(graph, state)
        observation = model_mod.preprocess_observation(None, observation, train=False)
        prefix, mask, ar = policy.embed_prefix(observation)
        (out, _), _ = policy.PaliGemma.llm([prefix, None], mask=make_attn_mask(mask, ar),
                                           positions=jnp.cumsum(mask, axis=1) - 1)
        m = mask[..., None].astype(out.dtype)
        return (out * m).sum(1) / m.sum(1)
    return state, jax.jit(run)


class Learner:
    """Per-task ridge model saved by train_distill.py: y = ((phi - mu) / sd) @ W + b."""

    def __init__(self, path):
        d = np.load(path)
        self.mu, self.sd, self.W, self.b = d["mu"], d["sd"], d["W"], d["b"]
        self.shape = tuple(d["shape"])
        self.s = d["resid_sd"] if "resid_sd" in d else None

    def __call__(self, phi):
        return (((phi - self.mu) / self.sd) @ self.W + self.b).reshape((-1,) + self.shape)


def perturb(pool, seeds, cm, calib):
    """Scripted pre-move: cm cm horizontally in a seed-specific direction, 2 cm up, gripper open."""
    W = len(pool.sims)
    acts = [None] * W
    for i, s in enumerate(seeds):
        a = np.random.default_rng(5000 + s).uniform(0, 2 * np.pi)
        v = np.array([np.cos(a) * cm, np.sin(a) * cm, 2.0])            # cm
        steps = int(np.ceil(np.abs(v).max() / 0.6))
        u = np.zeros((steps, 7), np.float32)
        for d, ax in enumerate("xyz"):
            ups = calib["axes"][("+" if v[d] >= 0 else "-") + ax]["unit_per_step"]
            u[:, d] = v[d] / steps / ups
        u[:, 6] = -1.0
        acts[i] = (np.clip(u, -1, 1), False)
    res = pool.call("execute_traj", acts)
    return [r[0] if r is not None else None for r in res]


def run_group(pool, backend, feat, args, lang, seeds, arm, learner, gif, record):
    W = len(pool.sims)
    per = [(s,) for s in seeds] + [None] * (W - len(seeds))
    obs = pool.call("episode", per)
    if args.perturb > 0:
        obs = perturb(pool, seeds, args.perturb, args.calib)
    scenes = pool.call("scene", [() if p else None for p in per])
    eps = [Ep(seeds[i], scenes[i], arm.endswith("_rec")) for i in range(len(seeds))]
    frames, recs = [], []
    while True:
        act = [i for i, e in enumerate(eps) if e.done is None and e.t < args.max_t]
        if not act:
            break
        n = min(args.exec, args.max_t - eps[act[0]].t)
        bt = Batch(backend, [obs[i] for i in act], lang)
        need_phi = record or arm in LEARNED
        phi = None
        if need_phi:
            f = np.asarray(feat[1](feat[0], bt.rep), np.float32)[:len(act)]
            phi = np.concatenate([f, np.stack(bt.states)], 1)
        Z = np.stack([eps[i].rng.standard_normal((backend.H, backend.internal_dim)).astype(np.float32) for i in act])
        if arm == "dsbc":
            mu = learner(phi)                                          # (n, H, 7)
            Z[:, :, :7] = mu + learner.s[None] * Z[:, :, :7]
        elif arm == "dsbc_paper":
            mu = learner(phi)                                          # (n, 7)
            Z[:, :, :7] = (mu + learner.s[None] * Z[:, 0, :7])[:, None, :]
        elif arm == "dsbc_map":
            Z[:, :, :3] += learner(phi)[:, None, :]                    # (n, 3) push on every row
        X0 = bt.run("denoise", Z)
        A0 = bt.env(X0)
        A = A0.copy()
        Zexec = Z.copy()
        steer = np.zeros(len(act), bool)
        push = np.zeros((len(act), 3), np.float32)
        if arm.endswith("_rec"):
            R = A0.copy()
            tgt = [eps[i].update(scenes[i], obs[i], n) for i in act]
            for k, (target, hand) in enumerate(tgt):
                if target is not None:
                    u, _ = command(hand, target, args.calib)
                    R[k, :, :3] = u[None]
                    steer[k] = True
            if steer.any() and arm == "frs_rec":
                ZR = bt.run("euler_reverse", bt.internal(R, X0))
                ZR[:, :, 7:] = Z[:, :, 7:]
                AF = bt.env(bt.run("denoise", ZR))
                A[steer] = AF[steer]
                Zexec[steer] = ZR[steer]
            elif steer.any() and arm == "frs_paper_rec":
                AP, ZP = frs_paper(bt, R, Z)
                A[steer] = AP[steer]
                Zexec[steer] = ZP[steer]
            elif steer.any() and arm in ("map_rec", "map_lam_rec"):
                want = (R[:, :n, :3] - A0[:, :n, :3]).mean(1) * (args.lam if arm == "map_lam_rec" else 1.0)
                AM, ZM, PM, _ = map_solve(bt, Z, A0, want, n)
                A[steer] = AM[steer]
                Zexec[steer] = ZM[steer]
                push[steer] = PM[steer]
        else:
            for k, i in enumerate(act):
                eps[i].update(scenes[i], obs[i], n)                     # bookkeeping only (no commander)
            if arm in ("rbc", "rbc_tr", "rbc_map"):
                d = learner(phi)                                       # (n, H, 6) or (n, H, 3)
                A[:, :, :d.shape[2]] = A0[:, :, :d.shape[2]] + d
        A = np.clip(A, -1, 1)
        exe = [None] * W
        for k, i in enumerate(act):
            exe[i] = (A[k][:n], gif and i == 0)
            eps[i].typs.append(typ(Zexec[k]))
            if steer[k]:
                eps[i].steered += 1
        if record:
            for k, i in enumerate(act):
                recs.append(dict(seed=eps[i].seed, t=eps[i].t, phi=phi[k], z=Zexec[k, :, :7], a0=A0[k], a=A[k],
                                 steer=bool(steer[k]), push=push[k]))
        res = pool.call("execute_traj", exe)
        new_scenes = pool.call("scene", [() if e is not None else None for e in exe])
        succ = pool.call("success", [() if e is not None else None for e in exe])
        for k, i in enumerate(act):
            e = eps[i]
            obs[i] = res[i][0]
            scenes[i] = new_scenes[i]
            if gif and i == 0:
                frames.extend(res[i][1][::2])
            e.t += n
            if succ[i]:
                e.done = e.t
    rows = []
    for i, e in enumerate(eps):
        _, obj, cont, _ = e.geom(scenes[i], obs[i])
        rows.append(dict(arm=arm, seed=e.seed, perturb=args.perturb, success=e.done is not None, steps=e.done or e.t,
                         first_hold=e.first_hold, knocked=e.knocked, steered_chunks=e.steered,
                         typ_mean=float(np.mean(e.typs)), cont_moved_cm=float(np.linalg.norm(cont - e.c0)) if e.c else None))
    return rows, frames, recs


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sim-python", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--suite", default="libero_90")
    p.add_argument("--task-ids", default="46")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--max-t", type=int, default=400)
    p.add_argument("--exec", type=int, default=5)
    p.add_argument("--arms", default="frs_rec")
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--num-steps", type=int, default=10)
    p.add_argument("--learners", default=None, help="dir with <task>_<arm>.npz from train_distill.py")
    p.add_argument("--perturbs", default="0", help="comma list of pre-move distances (cm)")
    p.add_argument("--probe", default=PROBE)
    p.add_argument("--gif-seeds", type=int, default=1)
    p.add_argument("--lam", type=float, default=None, help="map_lam_rec strength (default: --calib-json lam)")
    p.add_argument("--calib-json", default="runs/mapper_vs_frs/frs_vs_residual/calib/calib.json")
    a = p.parse_args(argv)
    if a.lam is None and "map_lam_rec" in a.arms:
        a.lam = float(json.loads(Path(a.calib_json).read_text())["lam"])
    a.task_list = [int(x) for x in a.task_ids.split(",") if x]
    a.task_id = a.task_list[0]
    a.arm_list = [x for x in a.arms.split(",") if x]
    a.perturb_list = [float(x) for x in a.perturbs.split(",") if x]
    a.perturb = 0.0
    assert all(x in ARMS for x in a.arm_list), a.arm_list
    if any(x in LEARNED for x in a.arm_list) and not a.learners:
        p.error("learner arms need --learners")
    return a


def main(argv=None):
    import argparse as _ap
    args = parse_args(argv)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    args.calib = calibrate(args.probe)
    backend = Pi0LiberoBackend(args.checkpoint, args.workers, args.num_steps)
    feat = build_features(backend)
    print(f"[frs_vs_residual] arms={args.arm_list} tasks={args.task_list} episodes={args.episodes} seed={args.seed} "
          f"perturbs={args.perturb_list}", flush=True)
    sim_args = _ap.Namespace(**{k: v for k, v in vars(args).items() if k != "calib"})
    for task in args.task_list:
        sim_args.task_id = args.task_id = task
        tdir = out / f"{args.suite}_{task}"
        tdir.mkdir(exist_ok=True)
        done = set()
        if (tdir / "episodes.jsonl").exists():
            for line in open(tdir / "episodes.jsonl"):
                r = json.loads(line)
                done.add((r["arm"], r["seed"], float(r["perturb"])))
        pool = Pool(sim_args, tdir, args.workers)
        try:
            lang = pool.info["language"]
            if not (tdir / "sanity.json").exists():
                chk = sanity(pool, backend, lang, args.seed)
                chk["language"] = lang
                (tdir / "sanity.json").write_text(json.dumps(chk))
            seeds_all = [args.seed + e for e in range(args.episodes)]
            for pert in args.perturb_list:
                args.perturb = pert
                for arm in args.arm_list:
                    learner = None
                    if arm in LEARNED:
                        cands = [Path(d) / f"{task}_{arm}.npz" for d in args.learners.split(",")]
                        path = next((c for c in cands if c.exists()), cands[0])
                        if not path.exists():
                            print(f"[frs_vs_residual] task={task} arm={arm}: no learner ({path.name}), skipped", flush=True)
                            continue
                        learner = Learner(path)
                    todo = [s for s in seeds_all if (arm, s, pert) not in done]
                    for g in range(0, len(todo), args.workers):
                        seeds = todo[g:g + args.workers]
                        t0 = time.monotonic()
                        gif = args.gif_seeds > 0 and seeds[0] < args.seed + args.gif_seeds
                        rows, frames, recs = run_group(pool, backend, feat, args, lang, seeds, arm, learner, gif,
                                                       record=arm.endswith("_rec"))
                        el = time.monotonic() - t0
                        if recs:
                            np.savez_compressed(tdir / f"rec_{arm}_{seeds[0]}.npz",
                                                **{k: np.stack([r[k] for r in recs]) for k in recs[0]})
                        with open(tdir / "episodes.jsonl", "a") as f:
                            for r in rows:
                                r.update(task=task, elapsed_s=el)
                                f.write(json.dumps(r) + "\n")
                        if frames:
                            _write_video(str(tdir / f"{arm}_p{pert:g}_ep{seeds[0]}_{'ok' if rows[0]['success'] else 'fail'}.gif"),
                                         [frames], fps=10)
                        print(f"[frs_vs_residual] task={task} arm={arm} perturb={pert:g} seeds={seeds[0]}-{seeds[-1]}: "
                              f"success={sum(r['success'] for r in rows)}/{len(rows)} "
                              f"typ={np.mean([r['typ_mean'] for r in rows]):.3f} {el:.0f}s", flush=True)
        finally:
            pool.close()
    print("===== frs_vs_residual stage2 collect wrote", out, flush=True)


if __name__ == "__main__":
    main()
