"""retarget_rl add-on (DESIGN_direction_commands.md, "+ DSRL"): DSRL around the paper's FRS, with direction-only commands.

Same commander, episode rules, noise streams and eval set as direction_commands.py (the paper's FRS alone: 26/30). On every
8-step chunk the step-1 SAC actor adds b * P(a) to noise dims 0-6 (the same 7-d vector on every row):
  commanded chunk: z = z_P + b * P(a); z_P = the paper's FRS noise for the command (frs_vs_residual rc.frs_paper: reference =
                   commanded translation, rotation 0, gripper 0, padding 0; 10 reverse-Euler steps; noise dims 0-6
                   averaged over the chunk rows; padding noise from z0)
  silent chunk:    z = z0 + b * P(a) (plain DSRL on pi0's own noise)
Reward per chunk: (d_before - d_after) / 10, d = hand-target horizontal distance in cm; +10 when the named object is the
first one lifted > 3 cm. The episode ends at the first lift or at HORIZON steps. Steering is not stopped at a gripper
close (as in direction_commands). The actor acts on every chunk.
Arms: pfrs_center (actor output 0 = direction_commands's frs_paper; checked against its log), pfrs_dsrl (trained, SAC and
settings of step 1: 800 episodes on initial states 100-129, eval every 200 on 140-149 x 3 targets, rl-seed 0).
--center mapper: the same with our mapper as the centre, pmap_center / pmap_dsrl. The mapper is the one of
frs_vs_residual (arm map_lam): push solved per chunk toward LAM = 0.53 x (command - pi0's own translation).
--center none: plain DSRL under the same episode rules, pplain_center (= pi0 alone) / pplain_dsrl.

    launch experiments.mapper_vs_frs.retarget_rl.direction_commands_dsrl --out runs/mapper_vs_frs/retarget_rl/frs_paper_dsrl --eval-seeds 140-149
"""

import json
from pathlib import Path
import sys
import time

import numpy as np

from rid.pi0_libero import Pi0LiberoBackend
from rid.mapper import NoiseMapper, calibrate
from rid.sim_pool import Decoder, Pool
from experiments.mapper_vs_frs.frs_vs_residual import run_steering as rc
from experiments.mapper_vs_frs.retarget_rl import dsrl as D
from experiments.mapper_vs_frs.retarget_rl.direction_commands import HORIZON, DirRunner

NAMES = {"frs": ("pfrs_center", "pfrs_dsrl"), "mapper": ("pmap_center", "pmap_dsrl"), "none": ("pplain_center", "pplain_dsrl")}
LAM = 0.53                                                # strength of the mapper in frs_vs_residual (its DESIGN.md, amendment 3)
REF_LOG = "runs/mapper_vs_frs/retarget_rl/frs_paper/frs_paper.jsonl"          # direction_commands's paper-FRS episodes (26/30)


def parse_args(argv=None):
    """Step 1's options plus --center."""
    argv = list(sys.argv[1:] if argv is None else argv)
    center = "frs"
    if "--center" in argv:
        i = argv.index("--center")
        center = argv[i + 1]
        del argv[i:i + 2]
    if center not in NAMES:
        raise SystemExit(f"--center must be one of {sorted(NAMES)}")
    a = D.parse_args(argv)                                # step-1 settings; --arms / --eval-arms are not used here
    a.center = center
    return a


def paper_noise(bt, R, Z):
    """rc.frs_paper without its decode: the executed noise only (same operations, same order)."""
    RP = np.zeros_like(R)
    RP[:, :, :3] = R[:, :, :3]
    ZP = bt.run("euler_reverse", bt.internal(RP, np.zeros_like(Z)))
    ZP[:, :, :7] = ZP[:, :, :7].mean(1, keepdims=True)
    ZP[:, :, 7:] = Z[:, :, 7:]
    return ZP


class DirDSRL(DirRunner):
    """direction_commands's direction commander and episode, with the step-1 actor on top; step() / reset() as dsrl.Runner,
    so dsrl.train and dsrl.run_eval drive it unchanged."""

    def reset(self, slots, idx, jobs):
        super().reset(slots, idx, jobs)
        for w in idx:
            s = slots[w]
            s.on, s.free, s.calls, s.arrived, s.kept, s.dmin = True, 0, 1, None, [], s.d     # as DirRunner.start
            s.U, s.c = np.zeros(3, np.float32), 0

    def feats(self, s):
        """15 numbers, as step 1, with the command (3) in place of the centre push (2) and the OOD flag (1)."""
        sc = s.scene
        obj = sc[s.named][:2] if s.named in sc else s.g
        f = np.concatenate([s.hand / 20.0, [s.grip * 10.0], (s.g - s.hand[:2]) / 10.0, (obj - s.hand[:2]) / 10.0,
                            [np.linalg.norm(s.g - s.hand[:2]) / 10.0, s.c / (HORIZON / D.SEG)], s.pred / 10.0, s.U])
        return f.astype(np.float32)

    def step(self, slots, arm, actor, agent, deterministic, zero_actor=False):
        a_, W, SEG = self.args, self.W, D.SEG
        ids = [w for w in range(W) if slots[w].active]
        if not ids:
            return [], []
        Z0 = {w: self.b.sample_noise(slots[w].rng, 1)[0] for w in ids}
        bt = rc.Batch(self.b, [slots[w].obs for w in ids], self.dec.language)
        Z = np.stack([Z0[w] for w in ids])
        A0 = bt.env(bt.run("denoise", Z))
        U, on = np.zeros((len(ids), 3), np.float32), np.zeros(len(ids), bool)
        for i, w in enumerate(ids):
            s = slots[w]
            hover = self.commanded(s)
            if hover is not None:
                U[i], _ = rc.command(s.hand, hover, self.m.calib)
                on[i] = bool(np.any(U[i]))
        R = A0.copy()
        R[:, :, :3] = U[:, None]
        ZC = Z.copy()
        if on.any():
            if a_.center == "frs":
                ZC[on] = paper_noise(bt, R, Z)[on]
            elif a_.center == "mapper":
                ZC[on] = rc.map_solve(bt, Z, A0, LAM * (R[:, :SEG, :3] - A0[:, :SEG, :3]).mean(1), SEG)[1][on]
        # actor
        trans = []
        for i, w in enumerate(ids):
            s = slots[w]
            s.pred, s.U = self.pred_xy(A0[i][:SEG]), U[i].copy()
            s.f = self.feats(s)
            if s.prev is not None:                         # complete last chunk's transition with this state
                trans.append((*s.prev, s.f, 0.0))
                s.prev = None
        F = np.stack([slots[w].f for w in ids])
        if arm.endswith("_center") or zero_actor:
            Aact = np.zeros((len(ids), D.ACT_DIM), np.float32)
        elif actor == "random":
            Aact = np.random.default_rng().uniform(-1, 1, (len(ids), D.ACT_DIM)).astype(np.float32)
        else:
            Aact = agent.act(F, deterministic)
        Zf = ZC.copy()
        Zf[:, :, :D.ACT_DIM] += a_.b * Aact[:, None, :]
        A = bt.env(bt.run("denoise", Zf))
        # execute 8 steps (no cut at a gripper close)
        per = [None] * W
        for i, w in enumerate(ids):
            s = slots[w]
            if on[i]:
                s.typs.append(D.typ(Zf[i]))
                k = rc.shrink(A[i], A0[i], R[i], SEG)
                if k is not None:
                    s.kept.append(k)
            s.oods.append(bool(on[i]))
            s.k += int(on[i])
            s.c += 1
            per[w] = (A[i, :SEG], False)
        res = self.pool.call("execute_traj", per)
        scs = self.pool.call("scene", [() if p is not None else None for p in per])
        done = []
        for i, w in enumerate(ids):
            s = slots[w]
            s.obs, rows = res[w][0], res[w][2]
            cl = np.flatnonzero(A[i, :SEG, 6] > 0)
            if s.close is None and cl.size and len(rows) > cl[0]:
                s.close = dict(t=int(s.t + cl[0] + 1), err=float(np.linalg.norm(rows[cl[0], :2] * 100 - s.g)),
                               commanded=bool(on[i]))
            s.t += SEG
            s.scene = D.bodies_cm(scs[w])
            d_before = s.d
            self._read(s)
            s.dmin = min(s.dmin, s.d)
            r = (d_before - s.d) / 10.0
            s.ret += r
            up = [k for k in s.scene if k in s.b0 and s.scene[k][2] - s.b0[k][2] > D.LIFT_CM]
            if up:
                s.lifted = max(up, key=lambda k: s.scene[k][2] - s.b0[k][2])
            if up or s.t >= HORIZON:
                named = s.lifted == s.named
                term = a_.lift_reward if named else 0.0
                trans.append((s.f, Aact[i], r + term, s.f, 1.0))
                s.ret += term
                med = lambda v: float(np.median(v)) if v else None
                done.append(dict(arm=arm, seed=s.seed, target=s.named, named_lift=named, lifted=s.lifted, close=s.close,
                                 steps=s.t, steer_chunks=s.k, arrived=s.arrived, dmin_cm=round(s.dmin, 2),
                                 typ=med(s.typs) if s.typs else float("nan"), kept=med(s.kept),
                                 ood_share=float(np.mean(s.oods)), ret=round(s.ret, 3)))
                s.active = False
            else:
                s.prev = (s.f, Aact[i], r)
        if done:
            self.progress(len(done))
        return done, trans


def check_reference(rec, path=REF_LOG):
    """The zero-actor arm must repeat direction_commands's frs_paper episodes (same commands, noise, simulator)."""
    p = Path(path)
    if not p.exists():
        return {}
    ref = {(e["seed"], e["target"]): e for e in map(json.loads, open(p))}
    mine = {(e["seed"], e["target"]): e for e in rec["episodes"]}
    keys = sorted(set(ref) & set(mine))
    if not keys:
        return {}
    return dict(ref_n=len(keys), ref_same_success=float(np.mean([ref[k]["named_lift"] == mine[k]["named_lift"] for k in keys])),
                ref_same_steps=float(np.mean([ref[k]["steps"] == mine[k]["steps"] for k in keys])),
                ref_success=int(sum(ref[k]["named_lift"] for k in keys)), mine_success=int(sum(mine[k]["named_lift"] for k in keys)))


def main(argv=None):
    args = parse_args(argv)
    CENTER, TRAIN = NAMES[args.center]
    n_ev = len(args.eval_seed_list) * args.n_targets
    args.status_target = n_ev + args.train_episodes + n_ev * (args.train_episodes // args.eval_every + 1)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise SystemExit(f"{out}/summary.json exists; use a new --out")
    (out / "args.json").write_text(json.dumps({k: v for k, v in vars(args).items()}, indent=1, default=str))
    backend = Pi0LiberoBackend(args.checkpoint, args.workers, args.num_steps)
    mapper = NoiseMapper(calibrate(args.probe), backend.H, backend.internal_dim)
    pool = Pool(args, out, args.workers)
    try:
        lang = pool.info["language"]
        dec = Decoder(backend, lang)
        runner = DirDSRL(pool, dec, backend, mapper, args)
        obs = pool.all("episode", args.seed)
        z = backend.sample_noise(np.random.default_rng(0), 1)
        a1, a2 = dec([obs[0]], z), dec([obs[0]], z)
        check = dict(determinism=float(np.max(np.abs(a1 - a2))))
        print(f"[retarget_rl] task {args.task_id} '{lang}'; same noise twice {check['determinism']:.3g}", flush=True)
        cdir = out / CENTER
        cdir.mkdir(exist_ok=True)
        if not (cdir / "eval.jsonl").exists():
            rec = D.run_eval(runner, CENTER, None, args, cdir / "eval.jsonl", "final")
        else:
            rec = json.loads(open(cdir / "eval.jsonl").readlines()[-1])
        check.update(check_reference(rec) if args.center == "frs" else {})
        print("[retarget_rl] sanity " + json.dumps(check), flush=True)
        (out / "sanity.json").write_text(json.dumps(check))
        adir = out / TRAIN
        adir.mkdir(exist_ok=True)
        if (adir / "ckpt.pt").exists() and (adir / "eval.jsonl").exists() and \
                any(json.loads(l)["tag"] == f"ep{args.train_episodes}" for l in open(adir / "eval.jsonl")):
            print(f"[retarget_rl] {TRAIN} already trained; skip", flush=True)
        else:
            for f in ("train.jsonl", "eval.jsonl"):
                (adir / f).unlink(missing_ok=True)
            print(f"[retarget_rl] ===== train {TRAIN}", flush=True)
            D.train(runner, TRAIN, args, adir)
    finally:
        pool.close()
    if args.status_tag:
        r = runner.last_eval or {}
        print(f"[{args.status_tag}-C] " + json.dumps(dict(name=args.name, episodes=runner.n_done,
                                                          seconds=round(time.monotonic() - runner.t0, 1),
                                                          base_success=r.get("named_lift", float("nan")))), flush=True)
    print("===== retarget_rl pfrs dsrl wrote", out, flush=True)


if __name__ == "__main__":
    main()
