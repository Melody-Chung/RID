"""retarget_rl step 2: zero-shot transfer of the step-1 policies to other libero_90 tasks (see DESIGN.md, "Step 2").

The actors trained on task 46 (no retraining) are evaluated on other living-room tasks. A target is admitted only if
the DSRL has seen that grasp: the same object (cream_cheese_1 / ketchup_1 / tomato_sauce_1, the step-1 targets) and a
start displacement d0 = target xy - hand xy within --cov-cm of some step-1 training episode with that object
("covered"). Uncovered targets are run as well and reported separately. Task 46 itself (eval seeds) is re-run first
as a check that the loaded checkpoints reproduce the step-1 final eval.

    launch experiments.mapper_vs_frs.retarget_rl.transfer --out runs/mapper_vs_frs/retarget_rl/transfer --tasks 46,47,48,49,50,...
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from rid.pi0_libero import Pi0LiberoBackend
from rid.mapper import NoiseMapper, calibrate
from rid.sim_pool import Decoder, Pool
from experiments.mapper_vs_frs.retarget_rl.dsrl import ACT_DIM, OBS_DIM, SAC, Runner, Slot, bodies_cm

NAMES = ("cream_cheese_1", "ketchup_1", "tomato_sauce_1")      # step-1 targets (task 46 "others", sorted)
ARMS = ("pi0", "center_only", "dsrl", "shift_dsrl", "residual_rl")


class TransferRunner(Runner):
    def reset(self, slots, idx, jobs):
        """jobs: (seed, target name, rng seed) for the slots in idx."""
        res = self.pool.call("episode", [(jobs[idx.index(w)][0],) if w in idx else None for w in range(self.W)])
        sc = self.pool.call("scene", [() if w in idx else None for w in range(self.W)])
        for w in idx:
            seed, name, rs = jobs[idx.index(w)]
            s = slots[w]
            s.active, s.seed, s.obs = True, seed, res[w]
            s.b0 = bodies_cm(sc[w])
            s.named = name
            s.g = s.b0[name][:2].copy()
            s.rng = np.random.default_rng(rs)
            s.phase, s.k, s.post, s.t = "steer", 0, 0, 0
            s.pending, s.prev, s.ret, s.close, s.lifted = None, None, 0.0, None, None
            s.typs, s.oods, s.scene = [], [], s.b0
            s.pred, s.czc, s.ood = np.zeros(2), np.zeros(2), False
            self._read(s)


def starts(pool, seeds):
    """(seed -> (hand xy cm, bodies cm, objects of interest)) for every seed, W at a time."""
    W, out = len(pool.sims), {}
    for i in range(0, len(seeds), W):
        chunk = seeds[i:i + W]
        per = [(s,) for s in chunk] + [None] * (W - len(chunk))
        obs = pool.call("episode", per)
        sc = pool.call("scene", [() if p is not None else None for p in per])
        for w, s in enumerate(chunk):
            out[s] = (np.asarray(obs[w]["robot0_eef_pos"], np.float64)[:2] * 100, bodies_cm(sc[w]),
                      list(sc[w]["objects_of_interest"]))
    return out


def evaluate(runner, arm, agent, jobs, log, tag, extra):
    slots = [Slot() for _ in range(runner.W)]
    jobs, out = list(jobs), []
    while jobs or any(s.active for s in slots):
        free = [w for w in range(runner.W) if not slots[w].active]
        if jobs and free:
            take = free[:len(jobs)]
            runner.reset(slots, take, [jobs.pop(0) for _ in take])
        eps, _ = runner.step(slots, arm, "policy", agent, True)
        out += eps
    for e in out:
        e.update(extra[(e["seed"], e["target"])])
    k = sum(e["named_lift"] for e in out)
    kc = sum(e["named_lift"] for e in out if e["covered"])
    nc = sum(e["covered"] for e in out)
    rec = dict(arm=arm, tag=tag, n=len(out), named_lift=k / max(len(out), 1), n_cov=nc, named_lift_cov=kc / max(nc, 1),
               episodes=out)
    with open(log, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"[retarget_rl] {tag} {arm}: named lift covered {kc}/{nc}, all {k}/{len(out)}", flush=True)
    return rec


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sim-python", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--probe", default="rid/assets/pi0_libero_mapper.json")
    p.add_argument("--suite", default="libero_90")
    p.add_argument("--tasks", default="46,47,48,49,50,51,52,53,54,55,56,57,58,59")
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--ckpt", default="shift_dsrl=runs/mapper_vs_frs/retarget_rl/dsrl/shift_dsrl/ckpt.pt,dsrl=runs/mapper_vs_frs/retarget_rl/dsrl/dsrl/ckpt.pt,"
                                      "residual_rl=runs/mapper_vs_frs/retarget_rl/dsrl_res013/residual_rl/ckpt.pt")
    p.add_argument("--train-task", type=int, default=46)
    p.add_argument("--train-seeds", default="100-129")
    p.add_argument("--eval-seeds", default="140-149")
    p.add_argument("--cov-cm", type=float, default=3.0, help="covered: d0 within this of a training d0, same object")
    p.add_argument("--covered-only", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--status-tag", default="", help="print progress lines")
    p.add_argument("--name", default="transfer")
    p.add_argument("--status-target", type=int, default=0)
    # step-1 settings (must match the trained runs)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.97)
    p.add_argument("--b", type=float, default=1.0)
    p.add_argument("--b-res", type=float, default=0.13, help="residual_rl range of the loaded residual checkpoint")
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
    a.train_seed_list, a.eval_seed_list = rng_list(a.train_seeds), rng_list(a.eval_seeds)
    a.task_list = [int(x) for x in a.tasks.split(",") if x]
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
    agents = {}
    for arm in ("shift_dsrl", "dsrl", "residual_rl"):
        if arm in args.arm_list:
            ag = SAC(OBS_DIM, ACT_DIM, args, 0)
            ag.actor.load_state_dict(torch.load(args.ckpt_map[arm], weights_only=False)["actor"])
            agents[arm] = ag

    # coverage reference: the step-1 training episodes' start displacements, per object
    args.task_id = args.train_task
    pool = Pool(args, out / "pool_ref", args.workers)
    try:
        ref = starts(pool, args.train_seed_list)
    finally:
        pool.close()
    d_ref = {n: np.array([ref[s][1][n][:2] - ref[s][0] for s in ref]) for n in NAMES}
    (out / "coverage_ref.json").write_text(json.dumps({n: d.round(2).tolist() for n, d in d_ref.items()}))
    print("[retarget_rl] training d0 (cm) per object: " + "; ".join(
        f"{n} x {d[:, 0].min():.1f}..{d[:, 0].max():.1f} y {d[:, 1].min():.1f}..{d[:, 1].max():.1f}"
        for n, d in d_ref.items()), flush=True)

    for tid in args.task_list:
        tdir = out / f"task{tid}"
        tdir.mkdir(exist_ok=True)
        if (tdir / "done").exists():
            print(f"[retarget_rl] task {tid} done; skip", flush=True)
            continue
        (tdir / "eval.jsonl").unlink(missing_ok=True)
        args.task_id = tid
        pool = Pool(args, tdir / "pool", args.workers)
        try:
            lang = pool.info["language"]
            st = starts(pool, args.eval_seed_list)
            jobs, extra, cov_rows = [], {}, []
            for s in args.eval_seed_list:
                hand, b0, interest = st[s]
                for n in NAMES:
                    if n not in b0 or n in interest:
                        continue
                    d0 = b0[n][:2] - hand
                    dist = float(np.min(np.linalg.norm(d_ref[n] - d0, axis=1)))
                    cov = dist <= args.cov_cm
                    cov_rows.append(dict(seed=s, target=n, d0=d0.round(2).tolist(), dist=round(dist, 2), covered=cov))
                    extra[(s, n)] = dict(task=tid, covered=cov, cov_dist=round(dist, 2), d0=d0.round(2).tolist())
                    if cov or not args.covered_only:
                        jobs.append((s, n, 1000 * s + 10 * NAMES.index(n)))
            (tdir / "coverage.json").write_text(json.dumps(dict(language=lang, rows=cov_rows)))
            nc = sum(r["covered"] for r in cov_rows)
            print(f"[retarget_rl] task {tid} '{lang}': {len(cov_rows)} targets, {nc} covered (<= {args.cov_cm} cm)", flush=True)
            if not jobs:
                (tdir / "done").write_text("no jobs\n")
                continue
            runner = TransferRunner(pool, Decoder(backend, lang), backend, mapper, args)
            for arm in args.arm_list:
                evaluate(runner, arm, agents.get(arm), jobs, tdir / "eval.jsonl", f"task{tid}", extra)
            (tdir / "done").write_text("ok\n")
        finally:
            pool.close()
    print("===== retarget_rl collect wrote", out, flush=True)


if __name__ == "__main__":
    main()
