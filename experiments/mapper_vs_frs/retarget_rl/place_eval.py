"""retarget_rl, placement evaluation of the direction-command runs (DESIGN_direction_commands.md, last section): success = the named object in the basket.

Until the named object is first lifted, every arm runs exactly as in their last evaluation (direction_commands_dsrl.DirDSRL:
same commander, noise streams, centres, trained ep800 actors). That part must repeat the old evaluation episode for episode.
After the lift the episode goes on with the container phase of frs_vs_residual (run_steering): while the object is held
(lifted > 3 cm, within 12 cm of the hand) the commander points 16 cm above the basket and goes silent on arrival (pi0 lowers
and releases by itself); if the object is no longer held and not in the basket, it points 8 cm above the object again.
Success = LIBERO's In(named, basket_1_contain_region) after an 8-step chunk; the episode ends at success or HORIZON steps.
A first lift of another object still ends the episode as a failure.

  --after steer      every arm keeps working; the actor's target inputs follow the commander's target (main)
  --after actor_off  the actor outputs 0 after the lift
  --after none       no steering after the lift (pi0 alone carries)

    launch experiments.mapper_vs_frs.retarget_rl.place_eval --out runs/mapper_vs_frs/retarget_rl/place/frs --arm frs --eval-seeds 140-149 --max-t 420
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
from experiments.mapper_vs_frs.retarget_rl.direction_commands_dsrl import LAM, DirDSRL, paper_noise
from experiments.mapper_vs_frs.retarget_rl.direction_commands import HORIZON as GRASP_HORIZON

HORIZON = 400                                   # LIBERO's libero_90 limit (openpi), also frs_vs_residual's
REGION, SOUP = "basket_1_contain_region", "alphabet_soup_1"
RUN = Path("runs/mapper_vs_frs/retarget_rl/panel_b")
# arm: (centre, trained actor folder under RUN or None, after-the-lift mode, main arm whose old grasp eval it must repeat)
ARMS = {
    "pi0": ("none", None, "steer", "pi0"),
    "plaindsrl": ("none", "pplain/pplain_dsrl", "steer", "plaindsrl"),
    "frs": ("frs", None, "steer", "frs"),
    "frsdsrl": ("frs", "pfrs/pfrs_dsrl", "steer", "frsdsrl"),
    "mapper": ("mapper", None, "steer", "mapper"),
    "mapperdsrl": ("mapper", "pmap/pmap_dsrl", "steer", "mapperdsrl"),
    "residual": ("residual", None, "steer", "residual"),
    "residual053": ("residual_lam", None, "steer", None),
    "plaindsrloff": ("none", "pplain/pplain_dsrl", "actor_off", "plaindsrl"),
    "frsdsrloff": ("frs", "pfrs/pfrs_dsrl", "actor_off", "frsdsrl"),
    "mapperdsrloff": ("mapper", "pmap/pmap_dsrl", "actor_off", "mapperdsrl"),
    "frsnocarry": ("frs", None, "none", "frs"),
    "mappernocarry": ("mapper", None, "none", "mapper"),
    "residualnocarry": ("residual", None, "none", "residual"),
    # added after the first full run (DESIGN_direction_commands.md, amendment 2): actor and centre both off after the lift, so every method
    # can be read as "steer to the grasp, then pi0 alone"
    "frsdsrlnocarry": ("frs", "pfrs/pfrs_dsrl", "none", "frsdsrl"),
    "mapperdsrlnocarry": ("mapper", "pmap/pmap_dsrl", "none", "mapperdsrl"),
    "residual053nocarry": ("residual_lam", None, "none", None),
}
REF = {"pi0": RUN / "pplain/pplain_center/eval.jsonl", "plaindsrl": RUN / "pplain/pplain_dsrl/eval.jsonl",
       "frs": RUN / "pfrs/pfrs_center/eval.jsonl", "frsdsrl": RUN / "pfrs/pfrs_dsrl/eval.jsonl",
       "mapper": RUN / "pmap/pmap_center/eval.jsonl", "mapperdsrl": RUN / "pmap/pmap_dsrl/eval.jsonl",
       "residual": Path("runs/mapper_vs_frs/retarget_rl/frs_paper/res_dir.jsonl")}


def parse_args(argv=None):
    """Step 1's options plus --arm."""
    argv = list(sys.argv[1:] if argv is None else argv)
    arm = None
    if "--arm" in argv:
        i = argv.index("--arm")
        arm = argv[i + 1]
        del argv[i:i + 2]
    if arm not in ARMS:
        raise SystemExit(f"--arm must be one of {list(ARMS)}")
    a = D.parse_args(argv)
    a.arm = arm
    a.center, a.ckpt, a.after, a.ref = ARMS[arm]
    return a


def load_actor(args, folder):
    import torch
    agent = D.SAC(D.OBS_DIM, D.ACT_DIM, args, 0)
    agent.actor.load_state_dict(torch.load(RUN / folder / "ckpt.pt", map_location="cpu")["actor"])
    return agent


def old_episodes(arm):
    p = REF.get(arm)
    if p is None or not p.exists():
        return {}
    rows = [json.loads(x) for x in open(p)]
    eps = rows[-1]["episodes"] if "episodes" in rows[-1] else rows          # eval.jsonl (one record per eval) or episode lines
    return {(e["seed"], e["target"]): e for e in eps}


class PlaceRunner(DirDSRL):
    def reset(self, slots, idx, jobs):
        super().reset(slots, idx, jobs)
        for w in idx:
            s = slots[w]
            s.stage, s.ph, s.tgt, s.calls2 = "grasp", None, None, 0
            s.cont = next(k for k in s.b0 if k.startswith("basket"))
            s.first_lift, s.placed, s.soup_in, s.drops, s.cont_arrived = None, None, None, 0, None
            s.k_carry, s.agree, s.trace = 0, [], []

    def holding(self, s):
        obj = s.scene[s.named]
        return bool(np.linalg.norm(obj - s.hand) < rc.HOLD_CM and obj[2] - s.b0[s.named][2] > rc.LIFT_CM)

    def new_target(self, s):
        s.calls2 += 1
        return s.scene[s.cont] + [0, 0, rc.CONT_DZ] if s.ph == "cont" else s.scene[s.named] + [0, 0, rc.OBJ_DZ]

    def commanded(self, s):
        if s.stage == "grasp":
            return super().commanded(s)                    # the commander of the direction-command runs, unchanged
        if self.args.after == "none":
            return None
        ph = "cont" if self.holding(s) else "obj"          # frs_vs_residual Ep.update: a phase change issues a new target
        if ph != s.ph:
            if s.ph == "cont":
                s.drops += 1
            s.ph, s.on, s.free, s.calls2 = ph, True, 0, 0
            s.tgt = self.new_target(s)
        d, (hx, hz) = s.hand - s.tgt, rc.ARRIVE[s.ph]
        if s.on and np.linalg.norm(d[:2]) < hx and abs(d[2]) < hz:
            s.on, s.free = False, 0
            if s.ph == "cont" and s.cont_arrived is None:
                s.cont_arrived = s.t
        elif not s.on and np.linalg.norm(d) > rc.RESUME_CM:
            s.on = True
        if not s.on:
            s.free += D.SEG
            if s.free > rc.FREE_LIMIT and s.calls2 < rc.MAX_CALLS:
                s.tgt, s.on, s.free = self.new_target(s), True, 0
        s.g = s.tgt[:2].copy()                             # the actor's target inputs follow the commander
        return s.tgt if s.on else None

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
        for i, w in enumerate(ids):
            s = slots[w]
            s.pred, s.U = self.pred_xy(A0[i][:SEG]), U[i].copy()
            s.f = self.feats(s)
        Aact = np.zeros((len(ids), D.ACT_DIM), np.float32)
        if agent is not None:
            Aact = np.concatenate([agent.act(slots[w].f[None], True) for w in ids])   # batch 1: the output does not depend on the schedule
            for i, w in enumerate(ids):
                if slots[w].stage == "carry" and a_.after != "steer":
                    Aact[i] = 0.0
        Zf = ZC.copy()
        Zf[:, :, :D.ACT_DIM] += a_.b * Aact[:, None, :]
        if agent is None and a_.center in ("none", "residual", "residual_lam"):
            A = A0.copy()                                  # same noise, same decode
        else:
            A = bt.env(bt.run("denoise", Zf))
        if on.any() and a_.center == "residual":           # direction_commands res_dir (frs_vs_residual direct)
            A[on] = np.clip(R, -1, 1)[on]
        elif on.any() and a_.center == "residual_lam":     # frs_vs_residual blend
            B = A0.copy()
            B[:, :, :3] = A0[:, :, :3] + LAM * (R[:, :, :3] - A0[:, :, :3])
            A[on] = np.clip(B, -1, 1)[on]
        per = [None] * W
        for i, w in enumerate(ids):
            s = slots[w]
            if on[i]:
                s.typs.append(D.typ(Zf[i]))
                k = rc.shrink(A[i], A0[i], R[i], SEG)
                if k is not None:
                    s.kept.append(k)
            s.oods.append(bool(on[i]))
            s.k += int(on[i] and s.stage == "grasp")
            s.k_carry += int(on[i] and s.stage == "carry")
            s.c += 1
            per[w] = (A[i, :SEG], False)
        res = self.pool.call("execute_traj", per)
        scs = self.pool.call("scene", [() if p is not None else None for p in per])
        inb = self.pool.call("contained", [([slots[w].named, SOUP], REGION) if per[w] is not None else None for w in range(W)])
        suc = self.pool.call("success", [() if p is not None else None for p in per])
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
            self._read(s)
            s.dmin = min(s.dmin, s.d) if s.stage == "grasp" else s.dmin
            s.agree.append(bool(inb[w][SOUP]) == bool(suc[w]))
            if s.soup_in is None and inb[w][SOUP]:
                s.soup_in = s.t
            s.trace.append([s.t, s.stage[0] + (s.ph or "")[:1], int(on[i]), round(float(A[i, :SEG, 6].mean()), 2),
                            *np.round(s.hand, 1).tolist(), *np.round(s.scene[s.named], 1).tolist()])
            wrong = False
            if s.stage == "grasp":
                up = [k for k in s.scene if k in s.b0 and s.scene[k][2] - s.b0[k][2] > D.LIFT_CM]
                if up:
                    s.lifted, s.first_lift = max(up, key=lambda k: s.scene[k][2] - s.b0[k][2]), s.t
                    if s.lifted == s.named:
                        s.stage = "carry"
                    else:
                        wrong = True
            if inb[w][s.named] and s.placed is None:
                s.placed = s.t
            if wrong or s.placed is not None or s.t >= HORIZON:
                med = lambda v: float(np.median(v)) if v else None
                named = s.lifted == s.named
                done.append(dict(arm=arm, seed=s.seed, target=s.named, placed=s.placed is not None, placed_t=s.placed,
                                 named_lift=named, named_lift_304=bool(named and s.first_lift <= GRASP_HORIZON),
                                 lifted=s.lifted, first_lift=s.first_lift, close=s.close, steps=s.t, drops=s.drops,
                                 cont_arrived=s.cont_arrived, cont0=np.round(s.b0[s.cont], 1).tolist(), soup_in=s.soup_in, steer_chunks=s.k, carry_chunks=s.k_carry,
                                 arrived=s.arrived, dmin_cm=round(s.dmin, 2), typ=med(s.typs), kept=med(s.kept),
                                 pred_agree=float(np.mean(s.agree)), trace=s.trace))
                s.active = False
        if done:
            self.progress(len(done))
        return done, []


def mcnemar(b, c):
    from math import comb
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def main(argv=None):
    args = parse_args(argv)
    args.status_target = len(args.eval_seed_list) * args.n_targets
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise SystemExit(f"{out}/summary.json exists; use a new --out")
    (out / "args.json").write_text(json.dumps(vars(args), indent=1, default=str))
    agent = load_actor(args, args.ckpt) if args.ckpt else None
    backend = Pi0LiberoBackend(args.checkpoint, args.workers, args.num_steps)
    mapper = NoiseMapper(calibrate(args.probe), backend.H, backend.internal_dim)
    pool = Pool(args, out, args.workers)
    t0 = time.monotonic()
    try:
        dec = Decoder(backend, pool.info["language"])
        runner = PlaceRunner(pool, dec, backend, mapper, args)
        obs = pool.all("episode", args.seed)
        z = backend.sample_noise(np.random.default_rng(0), 1)
        det = float(np.max(np.abs(dec([obs[0]], z) - dec([obs[0]], z))))
        print(f"[retarget_rl] arm {args.arm} (centre {args.center}, actor {args.ckpt}, after {args.after}); task {args.task_id} "
              f"'{pool.info['language']}'; same noise twice {det:.3g}", flush=True)
        slots = [D.Slot() for _ in range(runner.W)]
        jobs = [(seed, ti, 1000 * seed + 10 * ti) for seed in args.eval_seed_list for ti in range(args.n_targets)]   # as dsrl.run_eval
        eps, log = [], out / "episodes.jsonl"
        log.unlink(missing_ok=True)
        while jobs or any(s.active for s in slots):
            free = [w for w in range(runner.W) if not slots[w].active]
            if jobs and free:
                take = free[:len(jobs)]
                runner.reset(slots, take, [jobs.pop(0) for _ in take])
            new, _ = runner.step(slots, args.arm, "policy", agent, True)
            for e in new:
                eps.append(e)
                with open(log, "a") as f:
                    f.write(json.dumps(e) + "\n")
                print(f"[retarget_rl] {args.arm} seed={e['seed']} {e['target']}: placed={e['placed']} at {e['placed_t']} "
                      f"lifted={e['lifted']} at {e['first_lift']} drops={e['drops']} steps={e['steps']}", flush=True)
    finally:
        pool.close()
    old = old_episodes(args.ref) if args.ref else {}
    keys = sorted(set(old) & {(e["seed"], e["target"]) for e in eps})
    mine = {(e["seed"], e["target"]): e for e in eps}
    same = [old[k]["named_lift"] == mine[k]["named_lift_304"] and
            (not old[k]["named_lift"] or old[k]["steps"] == mine[k]["first_lift"]) for k in keys]
    same_outcome = [old[k]["named_lift"] == mine[k]["named_lift_304"] for k in keys]
    S = dict(arm=args.arm, center=args.center, actor=args.ckpt, after=args.after, n=len(eps),
             placed=int(sum(e["placed"] for e in eps)), named_lift=int(sum(e["named_lift"] for e in eps)),
             named_lift_304=int(sum(e["named_lift_304"] for e in eps)),
             placed_steps_median=float(np.median([e["placed_t"] for e in eps if e["placed"]])) if any(e["placed"] for e in eps) else None,
             soup_in=int(sum(e["soup_in"] is not None for e in eps)),
             sanity=dict(determinism=det, ref=args.ref, ref_n=len(keys), ref_same_grasp=float(np.mean(same)) if same else None,
                         ref_same_outcome=float(np.mean(same_outcome)) if same_outcome else None,
                         ref_named_lift=int(sum(old[k]["named_lift"] for k in keys)),
                         predicate_agree=float(np.mean([e["pred_agree"] for e in eps]))),
             seconds=round(time.monotonic() - t0, 1))
    (out / "summary.json").write_text(json.dumps(S, indent=1) + "\n")
    print("[retarget_rl] summary " + json.dumps(S), flush=True)
    if args.status_tag:
        print(f"[{args.status_tag}-C] " + json.dumps(dict(name=args.name, episodes=len(eps), seconds=S["seconds"],
                                                          base_success=S["placed"] / max(1, len(eps)))), flush=True)
    print("===== retarget_rl place wrote", out, flush=True)


if __name__ == "__main__":
    main()
