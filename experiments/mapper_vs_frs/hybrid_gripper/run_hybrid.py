"""hybrid_gripper: position by action residual, gripper by noise (see DESIGN.md).

Arms combine a position route (N = noise centre, R = xy action residual) with a gripper route (P = pi0, GN = noise
dim-6 push, GR = gripper action), on retarget_rl's "grasp the other object" setting, plus retarget_rl's RL checkpoints.

    launch experiments.mapper_vs_frs.hybrid_gripper.run_hybrid --out runs/mapper_vs_frs/hybrid_gripper/full
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from rid.pi0_libero import Pi0LiberoBackend
from rid.mapper import NoiseMapper, calibrate
from rid.sim_pool import Decoder, Pool
from experiments.mapper_vs_frs.retarget_rl.dsrl import ACT_DIM, OBS_DIM, SAC, SEG, LIFT_CM, POST_STEPS, typ
from experiments.mapper_vs_frs.retarget_rl.transfer import NAMES, TransferRunner, evaluate, starts

# arm -> (position route, gripper route)
HYBRID = {"centre_only": ("N", "P"), "res_xy": ("R", "P"), "res_gnoise": ("R", "GN"),
          "res_gnoise_close": ("R", "GNc"), "res_gres": ("R", "GR"), "centre_gnoise": ("N", "GN"),
          "centre_gres": ("N", "GR")}
RL = ("shift_dsrl", "residual_rl")
ARMS = tuple(HYBRID) + RL


class HybridRunner(TransferRunner):
    def reset(self, slots, idx, jobs):
        super().reset(slots, idx, jobs)
        for w in idx:
            slots[w].near, slots[w].gpush = False, []

    def step(self, slots, arm, actor, agent, deterministic, zero_actor=False):
        if arm not in HYBRID:
            return super().step(slots, arm, actor, agent, deterministic, zero_actor)
        a_, W = self.args, self.W
        pos, grip = HYBRID[arm]
        g_amp = a_.alpha * self.m.calib["grip_noise"]
        act_ids = [w for w in range(W) if slots[w].active]
        steer = [w for w in act_ids if slots[w].phase == "steer"]
        Z0 = {w: self.b.sample_noise(slots[w].rng, 1)[0] for w in act_ids}
        Zg, gsign = {}, {}
        for w in act_ids:
            s, z = slots[w], Z0[w].copy()
            gsign[w] = 0.0
            if s.phase == "steer" and grip != "P":
                s.near = s.near or s.d <= a_.near_cm                    # latched
                gsign[w] = 1.0 if s.near else (-1.0 if grip in ("GN", "GR") else 0.0)
                if grip in ("GN", "GNc"):
                    z[:, 6] += gsign[w] * g_amp
            Zg[w] = z
        base = {}
        if steer:
            A = self.dec([slots[w].obs for w in steer], [Zg[w] for w in steer])
            base = {w: A[i] for i, w in enumerate(steer)}
        Zf, chunks = {}, {}
        for w in act_ids:
            s = slots[w]
            if s.phase != "steer":
                Zf[w] = Z0[w]
                continue
            s.pred = self.pred_xy(base[w][:SEG])
            u = self.wish(s, base[w])
            if pos == "N":                                  # re-decode as retarget_rl does, so centre_only reproduces it
                zc, s.ood = self.centre(u)
                Zf[w] = Zg[w] + zc
            else:
                c = base[w].copy()
                c[:, :2] += u[None]
                s.ood = False
                chunks[w] = c
                Zf[w] = Zg[w]
        todo = [w for w in act_ids if w not in chunks]
        if todo:
            A = self.dec([slots[w].obs for w in todo], [Zf[w] for w in todo])
            for i, w in enumerate(todo):
                chunks[w] = A[i]
        per = [None] * W
        for w in act_ids:
            s = slots[w]
            c = chunks[w]
            if s.phase == "steer" and grip == "GR":
                c[:, 6] = gsign[w]
            c = np.clip(c, -1, 1)
            chunks[w] = c
            n = SEG
            if s.phase == "steer":
                cl = np.flatnonzero(c[:SEG, 6] > 0)
                if cl.size:
                    n = int(cl[0]) + 1
                s.typs.append(typ(Zf[w]))
                s.oods.append(bool(s.ood))
                s.gpush.append(gsign[w])
            s.n = n
            per[w] = (c[:n], False)
        res = self.pool.call("execute_traj", per)
        scs = self.pool.call("scene", [() if p is not None else None for p in per])
        from experiments.mapper_vs_frs.retarget_rl.dsrl import bodies_cm
        done_eps = []
        for w in act_ids:
            s = slots[w]
            s.obs = res[w][0]
            rows = res[w][2]
            s.t += s.n
            s.scene = bodies_cm(scs[w])
            self._read(s)
            up = [k for k in s.scene if k in s.b0 and s.scene[k][2] - s.b0[k][2] > LIFT_CM]
            if up and s.lifted is None:
                s.lifted = max(up, key=lambda k: s.scene[k][2] - s.b0[k][2])
            if s.phase == "steer":
                s.k += 1
                closed = chunks[w][s.n - 1, 6] > 0
                if closed:
                    p = rows[s.n - 1, :3] * 100
                    s.close = dict(t=s.t, xy=p[:2].round(2).tolist(), err=float(np.linalg.norm(p[:2] - s.g)),
                                   dz=float(p[2] - s.b0[s.named][2]), near=bool(s.near))
                if closed or s.k >= a_.max_chunks:
                    s.phase, s.post = "post", 0
            else:
                s.post += s.n
            if s.phase == "post" and (s.lifted is not None or s.post >= POST_STEPS):
                done_eps.append(dict(seed=s.seed, target=s.named, named_lift=s.lifted == s.named, lifted=s.lifted,
                                     close=s.close, steer_chunks=s.k, ret=0.0,
                                     typ=float(np.nanmean(s.typs)) if s.typs else float("nan"),
                                     ood_share=float(np.mean(s.oods)) if s.oods else 0.0, steps=s.t,
                                     far_chunks=int(sum(g < 0 for g in s.gpush)),
                                     near_chunks=int(sum(g > 0 for g in s.gpush))))
                s.active = False
        return done_eps, []


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sim-python", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--probe", default="rid/assets/pi0_libero_mapper.json")
    p.add_argument("--suite", default="libero_90")
    p.add_argument("--tasks", default="46:140-169,47:140-149,48:140-149,49:140-149", help="task:seeds,...")
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--ckpt", default="shift_dsrl=runs/mapper_vs_frs/retarget_rl/dsrl/shift_dsrl/ckpt.pt,"
                                      "residual_rl=runs/mapper_vs_frs/retarget_rl/dsrl_res013/residual_rl/ckpt.pt")
    p.add_argument("--near-cm", type=float, default=2.0)
    p.add_argument("--alpha", type=float, default=0.35, help="gripper noise push, x the direction_templates grip template")
    p.add_argument("--workers", type=int, default=8)
    # retarget_rl settings (must match the trained checkpoints)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.97)
    p.add_argument("--b", type=float, default=1.0)
    p.add_argument("--b-res", type=float, default=0.13)
    p.add_argument("--u-max", type=float, default=1.0)
    p.add_argument("--max-push", type=float, default=8.0)
    p.add_argument("--max-chunks", type=int, default=30)
    p.add_argument("--lift-reward", type=float, default=10.0)
    p.add_argument("--max-t", type=int, default=320)
    p.add_argument("--num-steps", type=int, default=10)
    a = p.parse_args(sys.argv[1:] if argv is None else argv)

    def rng_list(x):
        lo, _, hi = x.partition("-")
        return list(range(int(lo), int(hi or lo) + 1))
    a.task_seeds = [(int(t), rng_list(s)) for t, s in (x.split(":") for x in a.tasks.split(",") if x)]
    a.arm_list = [x for x in a.arms.split(",") if x]
    a.ckpt_map = dict(kv.split("=", 1) for kv in a.ckpt.split(",") if kv)
    bad = [x for x in a.arm_list if x not in ARMS]
    if bad:
        p.error(f"bad arms {bad}")
    return a


def main(argv=None):
    import torch
    args = parse_args(argv)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise SystemExit(f"{out}/summary.json exists; use a new --out")
    (out / "args.json").write_text(json.dumps(vars(args), indent=1, default=str))
    backend = Pi0LiberoBackend(args.checkpoint, args.workers, args.num_steps)
    mapper = NoiseMapper(calibrate(args.probe), backend.H, backend.internal_dim)
    print(f"[hybrid_gripper] grip template {mapper.calib['grip_noise']:.2f} x {args.alpha}, near {args.near_cm} cm, "
          f"arms {args.arm_list}", flush=True)
    agents = {}
    for arm in RL:
        if arm in args.arm_list:
            ag = SAC(OBS_DIM, ACT_DIM, args, 0)
            ag.actor.load_state_dict(torch.load(args.ckpt_map[arm], weights_only=False)["actor"])
            agents[arm] = ag
    for tid, seeds in args.task_seeds:
        tdir = out / f"task{tid}"
        tdir.mkdir(exist_ok=True)
        if (tdir / "done").exists():
            print(f"[hybrid_gripper] task {tid} done; skip", flush=True)
            continue
        done_arms = set()
        if (tdir / "eval.jsonl").exists():
            done_arms = {json.loads(l)["arm"] for l in open(tdir / "eval.jsonl")}
        args.task_id = tid
        pool = Pool(args, tdir / "pool", args.workers)
        try:
            lang = pool.info["language"]
            st = starts(pool, seeds)
            jobs, extra = [], {}
            for s in seeds:
                hand, b0, interest = st[s]
                for n in NAMES:
                    if n in b0 and n not in interest:
                        jobs.append((s, n, 1000 * s + 10 * NAMES.index(n)))
                        extra[(s, n)] = dict(task=tid, covered=True, d0=(b0[n][:2] - hand).round(2).tolist())
            runner = HybridRunner(pool, Decoder(backend, lang), backend, mapper, args)
            if not done_arms:
                o = pool.all("episode", seeds[0])
                z = backend.sample_noise(np.random.default_rng(0), 1)
                det = float(np.max(np.abs(runner.dec([o[0]], z) - runner.dec([o[0]], z))))
                print(f"[hybrid_gripper] task {tid} '{lang}': {len(jobs)} episodes per arm; same noise twice {det:.3g}", flush=True)
            for arm in args.arm_list:
                if arm in done_arms:
                    continue
                rec = evaluate(runner, arm, agents.get(arm), jobs, tdir / "eval.jsonl", f"task{tid}", extra)
                errs = [e["close"]["err"] for e in rec["episodes"] if e["close"]]
                print(f"[hybrid_gripper] task{tid} {arm}: named lift {sum(e['named_lift'] for e in rec['episodes'])}/{rec['n']}"
                      f", close err median {np.median(errs) if errs else float('nan'):.1f}", flush=True)
            (tdir / "done").write_text("ok\n")
        finally:
            pool.close()
    print("===== hybrid_gripper collect wrote", out, flush=True)


if __name__ == "__main__":
    main()
