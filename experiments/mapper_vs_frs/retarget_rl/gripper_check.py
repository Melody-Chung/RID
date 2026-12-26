"""retarget_rl, check on the direction-command runs (2026-12-25): why does FRS (paper) + DSRL close the gripper in the first 8 steps, and the
mapper + DSRL never?

First chunk of every eval episode (initial states 140-149 x 3 targets), with the noise stream, commander and centres of
direction_commands_dsrl.py, so the numbers belong to the very chunks the eval executed. For three centres (pi0's own noise, the
paper's FRS noise, the mapper's noise):
  - the gripper action of the 8 executed rows (env units; > 0 closes);
  - the smallest push on noise dim 6 (the gripper's noise dim, the same on every row) that makes a row close, for
    each sign, searched over 0.25 ... 3.0;
  - the share of chunks that close with a random actor action (uniform in [-1, 1] on dims 0-6, as in DSRL's warm-up);
  - with the trained actor of that centre (deterministic output at this first state): its dim-6 value and whether the
    chunk closes. For FRS this must match the eval's early closes (runs/mapper_vs_frs/retarget_rl/panel_b/pfrs/pfrs_dsrl, ep800).

    launch experiments.mapper_vs_frs.retarget_rl.gripper_check --out runs/mapper_vs_frs/retarget_rl/gripper_check
"""

import json
from pathlib import Path

import numpy as np

from rid.pi0_libero import Pi0LiberoBackend
from rid.mapper import NoiseMapper, calibrate
from rid.sim_pool import Decoder, Pool
from experiments.mapper_vs_frs.frs_vs_residual import run_steering as rc
from experiments.mapper_vs_frs.retarget_rl import dsrl as D
from experiments.mapper_vs_frs.retarget_rl import direction_commands_dsrl as F

RUN = Path("runs/mapper_vs_frs/retarget_rl/panel_b")
PUSHES = np.arange(1, 13) * 0.25
N_RANDOM = 8


def parse_args(argv=None):
    return F.parse_args(argv)


def actor(args, path):
    agent = D.SAC(D.OBS_DIM, D.ACT_DIM, args, 0)
    import torch
    agent.actor.load_state_dict(torch.load(path, map_location="cpu")["actor"])
    return agent


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise SystemExit(f"{out}/summary.json exists; use a new --out")
    backend = Pi0LiberoBackend(args.checkpoint, args.workers, args.num_steps)
    mapper = NoiseMapper(calibrate(args.probe), backend.H, backend.internal_dim)
    pool = Pool(args, out, args.workers)
    agents = {"frs": actor(args, RUN / "pfrs/pfrs_dsrl/ckpt.pt"), "mapper": actor(args, RUN / "pmap/pmap_dsrl/ckpt.pt")}
    rng = np.random.default_rng(0)
    rows = []
    try:
        dec = Decoder(backend, pool.info["language"])
        r = F.DirDSRL(pool, dec, backend, mapper, args)
        slots = [D.Slot() for _ in range(r.W)]
        jobs = [(seed, ti, 1000 * seed + 10 * ti) for seed in args.eval_seed_list for ti in range(args.n_targets)]
        while jobs:
            take = list(range(min(r.W, len(jobs))))
            batch = [jobs.pop(0) for _ in take]
            r.reset(slots, take, batch)
            Z = np.stack([backend.sample_noise(slots[w].rng, 1)[0] for w in take])
            bt = rc.Batch(backend, [slots[w].obs for w in take], dec.language)
            A0 = bt.env(bt.run("denoise", Z))
            U = np.zeros((len(take), 3), np.float32)
            for i, w in enumerate(take):
                hover = r.commanded(slots[w])
                if hover is not None:
                    U[i], _ = rc.command(slots[w].hand, hover, mapper.calib)
            R = A0.copy()
            R[:, :, :3] = U[:, None]
            C = {"pi0": Z, "frs": F.paper_noise(bt, R, Z),
                 "mapper": rc.map_solve(bt, Z, A0, F.LAM * (R[:, :D.SEG, :3] - A0[:, :D.SEG, :3]).mean(1), D.SEG)[1]}
            feats = []
            for i, w in enumerate(take):
                s = slots[w]
                s.pred, s.U = r.pred_xy(A0[i][:D.SEG]), U[i].copy()
                feats.append(r.feats(s))
            feats = np.stack(feats)
            grip = lambda Zx: bt.env(bt.run("denoise", Zx))[:, :D.SEG, 6]          # (k, 8)
            res = {}
            for name, Zc in C.items():
                g0 = grip(Zc)
                need = {+1: np.full(len(take), np.nan), -1: np.full(len(take), np.nan)}
                for sign in (+1, -1):
                    for d in PUSHES:
                        Zp = Zc.copy()
                        Zp[:, :, 6] += sign * d
                        hit = (grip(Zp) > 0).any(1) & np.isnan(need[sign])
                        need[sign][hit] = d
                rnd = np.zeros(len(take))
                for _ in range(N_RANDOM):
                    Zp = Zc.copy()
                    Zp[:, :, :D.ACT_DIM] += args.b * rng.uniform(-1, 1, (len(take), D.ACT_DIM))[:, None, :]
                    rnd += (grip(Zp) > 0).any(1)
                res[name] = dict(g0=g0, need_up=need[+1], need_down=need[-1], rnd=rnd / N_RANDOM, z6=Zc[:, 0, 6])
                if name in agents:
                    a = agents[name].act(feats, True)
                    Zp = Zc.copy()
                    Zp[:, :, :D.ACT_DIM] += args.b * a[:, None, :]
                    res[name].update(actor_a6=a[:, 6], actor_close=(grip(Zp) > 0).any(1), actor_absmax=np.abs(a).max(1))
            for i, (seed, ti, _) in enumerate(batch):
                row = dict(seed=seed, target=slots[take[i]].named)
                for name, v in res.items():
                    for k, x in v.items():
                        row[f"{name}_{k}"] = (x[i].round(3).tolist() if np.ndim(x) == 2 else
                                              (bool(x[i]) if x.dtype == bool else float(x[i])))
                rows.append(row)
                print("[retarget_rl] " + json.dumps(row), flush=True)
            for w in take:
                slots[w].active = False
    finally:
        pool.close()
    with open(out / "rows.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    # compare with the eval's early closes (first close in steps 1-8)
    ev = {}
    for name, arm in (("frs", "pfrs/pfrs_dsrl"), ("mapper", "pmap/pmap_dsrl")):
        last = [json.loads(l) for l in open(RUN / arm / "eval.jsonl")][-1]
        ev[name] = {(e["seed"], e["target"]): bool(e["close"] and e["close"]["t"] <= D.SEG) for e in last["episodes"]}
    S = {}
    for name in ("pi0", "frs", "mapper"):
        g = np.array([max(row[f"{name}_g0"]) for row in rows])
        nu = np.array([row[f"{name}_need_up"] for row in rows])
        nd = np.array([row[f"{name}_need_down"] for row in rows])
        nmin = np.fmin(nu, nd)
        S[name] = dict(n=len(rows), grip_max_median=float(np.median(g)), grip_max_range=[float(g.min()), float(g.max())],
                       already_closing=int((g > 0).sum()), push_to_close_median=float(np.nanmedian(nmin)) if np.isfinite(nmin).any() else None,
                       no_close_up_to_3=int(np.isnan(nmin).sum()), closes_with_push_le_1=int((nmin <= 1.0).sum()),
                       random_actor_close_share=float(np.mean([row[f"{name}_rnd"] for row in rows])),
                       noise_dim6_median=float(np.median([row[f"{name}_z6"] for row in rows])))
        if name in ev:
            pred = {(row["seed"], row["target"]): row[f"{name}_actor_close"] for row in rows}
            S[name].update(trained_actor_closes=int(sum(pred.values())), eval_early_closes=int(sum(ev[name].values())),
                           agree_with_eval=float(np.mean([pred[k] == ev[name][k] for k in pred if k in ev[name]])),
                           trained_actor_a6_median=float(np.median([row[f"{name}_actor_a6"] for row in rows])))
    (out / "summary.json").write_text(json.dumps(S, indent=1) + "\n")
    print(json.dumps(S, indent=1))
    print("===== retarget_rl gripper check wrote", out, flush=True)


if __name__ == "__main__":
    main()
