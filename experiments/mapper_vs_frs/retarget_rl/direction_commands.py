"""retarget_rl add-on (DESIGN_direction_commands.md): the paper's FRS against our mapper and a residual, all with the same direction-only commands.

    launch experiments.mapper_vs_frs.retarget_rl.direction_commands --out runs/mapper_vs_frs/retarget_rl/frs_paper --eval-seeds 140-149
"""

import json
from pathlib import Path
import time

import numpy as np

from rid.pi0_libero import Pi0LiberoBackend
from rid.mapper import NoiseMapper, Segment, calibrate
from rid.sim_pool import Decoder, Pool
from experiments.mapper_vs_frs.frs_vs_residual import run_steering as rc
from experiments.mapper_vs_frs.retarget_rl.dsrl import LIFT_CM, SEG, Runner, Slot, bodies_cm, parse_args, typ

ARMS = ("frs_paper", "map_dir", "res_dir")
HORIZON = 304                    # steps; 30 steering chunks + 64 steps, the longest episode of step 1


class DirRunner(Runner):
    def commanded(self, s):
        """frs_vs_residual commander: the hover point while it steers, None while it is silent."""
        hover = np.array([s.g[0], s.g[1], s.b0[s.named][2] + rc.OBJ_DZ])
        d, (hx, hz) = s.hand - hover, rc.ARRIVE["obj"]
        if s.on and np.linalg.norm(d[:2]) < hx and abs(d[2]) < hz:
            s.on, s.free = False, 0
            s.arrived = s.t if s.arrived is None else s.arrived
        elif not s.on and np.linalg.norm(d) > rc.RESUME_CM:
            s.on = True
        if not s.on:
            s.free += SEG
            if s.free > rc.FREE_LIMIT and s.calls < rc.MAX_CALLS:
                s.on, s.free, s.calls = True, 0, s.calls + 1
        return hover if s.on else None

    def dstep(self, slots, arm):
        W = self.W
        ids = [w for w in range(W) if slots[w].active]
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
        A, ZX = A0.copy(), Z.copy()
        if on.any():
            if arm == "frs_paper":
                AS, ZS = rc.frs_paper(bt, R, Z)
            elif arm == "map_dir":
                ZS = Z.copy()
                for i in np.flatnonzero(on):
                    u6 = np.zeros(6)
                    u6[:3] = (R - A0)[i, :SEG, :3].mean(0)
                    ZS[i] = Z[i] + np.clip(self.m.delta(Segment("c", SEG, {}, None), u6), -self.args.max_push, self.args.max_push)
                AS = bt.env(bt.run("denoise", ZS))
            else:
                AS, ZS = np.clip(R, -1, 1), Z
            A[on], ZX[on] = AS[on], ZS[on]
        per = [None] * W
        for i, w in enumerate(ids):
            s = slots[w]
            if on[i]:
                s.typs.append(typ(ZX[i]))
                k = rc.shrink(A[i], A0[i], R[i], SEG)
                if k is not None:
                    s.kept.append(k)
            s.k += int(on[i])
            per[w] = (A[i, :SEG], False)
        res = self.pool.call("execute_traj", per)
        scs = self.pool.call("scene", [() if p is not None else None for p in per])
        done = []
        for i, w in enumerate(ids):
            s = slots[w]
            s.obs, rows = res[w][0], res[w][2]
            cl = np.flatnonzero(A[i, :SEG, 6] > 0)
            if s.close is None and cl.size and len(rows) > cl[0]:
                s.close = dict(t=int(s.t + cl[0] + 1), err=float(np.linalg.norm(rows[cl[0], :2] * 100 - s.g)), commanded=bool(on[i]))
            s.t += SEG
            s.scene = bodies_cm(scs[w])
            self._read(s)
            s.dmin = min(s.dmin, s.d)
            up = [k for k in s.scene if k in s.b0 and s.scene[k][2] - s.b0[k][2] > LIFT_CM]
            if up:
                s.lifted = max(up, key=lambda k: s.scene[k][2] - s.b0[k][2])
            if up or s.t >= HORIZON:
                f = lambda v: float(np.median(v)) if v else None
                done.append(dict(arm=arm, seed=s.seed, target=s.named, named_lift=s.lifted == s.named, lifted=s.lifted, close=s.close, steps=s.t,
                                 steer_chunks=s.k, arrived=s.arrived, dmin_cm=round(s.dmin, 2), typ=f(s.typs), kept=f(s.kept)))
                s.active = False
        return done

    def start(self, slots, take, jobs):
        self.reset(slots, take, jobs)
        for w in take:
            s = slots[w]
            s.on, s.free, s.calls, s.arrived, s.kept, s.dmin = True, 0, 1, None, [], s.d


def run_arm(r, arm, args, path):
    slots = [Slot() for _ in range(r.W)]
    jobs = [(seed, ti, 1000 * seed + 10 * ti) for seed in args.eval_seed_list for ti in range(args.n_targets)]     # as dsrl.run_eval
    out, t0 = [], time.monotonic()
    while jobs or any(s.active for s in slots):
        free = [w for w in range(r.W) if not slots[w].active]
        if jobs and free:
            take = free[:len(jobs)]
            r.start(slots, take, [jobs.pop(0) for _ in take])
        for e in r.dstep(slots, arm):
            out.append(e)
            with open(path, "a") as f:
                f.write(json.dumps(e) + "\n")
            print(f"[retarget_rl] {arm} seed={e['seed']} {e['target']}: lifted={e['lifted']} success={e['named_lift']} steps={e['steps']} "
                  f"commanded={e['steer_chunks']} arrived={e['arrived']} dmin={e['dmin_cm']} kept={e['kept']} typ={e['typ']}", flush=True)
    med = lambda k: float(np.median([e[k] for e in out if e[k] is not None])) if any(e[k] is not None for e in out) else None
    print(f"[retarget_rl] ARM {arm}: {sum(e['named_lift'] for e in out)}/{len(out)} arrived {sum(e['arrived'] is not None for e in out)} "
          f"kept {med('kept')} typ {med('typ')} | {time.monotonic() - t0:.0f} s", flush=True)
    return out


def mcnemar(b, c):
    from math import comb
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def main():
    args = parse_args()
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise SystemExit(f"{out}/summary.json exists; use a new --out")
    backend = Pi0LiberoBackend(args.checkpoint, args.workers, args.num_steps)
    mapper = NoiseMapper(calibrate(args.probe), backend.H, backend.internal_dim)
    pool = Pool(args, out, args.workers)
    R = {}
    try:
        dec = Decoder(backend, pool.info["language"])
        r = DirRunner(pool, dec, backend, mapper, args)
        print(f"[retarget_rl] task {args.task_id} '{pool.info['language']}'", flush=True)
        for arm in ARMS:
            path = out / f"{arm}.jsonl"
            path.unlink(missing_ok=True)
            R[arm] = run_arm(r, arm, args, path)
    finally:
        pool.close()
    D = {a: {(e["seed"], e["target"]): e["named_lift"] for e in v} for a, v in R.items()}
    J = {a: dict(success=sum(d.values()), n=len(d)) for a, d in D.items()}
    for a, b in (("map_dir", "frs_paper"), ("res_dir", "frs_paper"), ("map_dir", "res_dir")):
        x, y = (sum(D[p][k] and not D[q][k] for k in D[p]) for p, q in ((a, b), (b, a)))
        J[f"{a} - {b}"] = dict(only_first=x, only_second=y, p=mcnemar(x, y))
    (out / "summary.json").write_text(json.dumps(J, indent=1) + "\n")
    print(json.dumps(J, indent=1))
    print("===== FRS PAPER EVAL WROTE", out, flush=True)


if __name__ == "__main__":
    main()
