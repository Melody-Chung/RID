"""direction_only: steering with a direction only (no positions, no controller); see DESIGN.md.

Reuses retarget_rl's Runner / SAC / train loop; only the wish (a fixed push s * direction), the actor's features (no
positions) and the reward (sparse: the per-chunk progress term is zeroed) change.

    launch experiments.mapper_vs_frs.direction_only.run_directions --out runs/mapper_vs_frs/direction_only/full
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from rid.pi0_libero import Pi0LiberoBackend
from rid.mapper import NoiseMapper, calibrate
from rid.sim_pool import Decoder, Pool
from experiments.mapper_vs_frs.retarget_rl.dsrl import OBS_DIM, Runner, bodies_cm, run_eval, train

CONTAINERS = ("basket", "tray", "plate", "bowl")


def command(v, keep=0.4):
    """xy vector -> unit direction over the axes whose component is > keep of its length ("+y", "-x +y", ...)."""
    n = np.linalg.norm(v)
    d = np.where(np.abs(v) > keep * n, np.sign(v), 0.0)
    return d / np.linalg.norm(d)


def words(d):
    return " ".join(f"{'+' if c > 0 else '-'}{ax}" for c, ax in zip(d, "xy") if c != 0)


class DirRunner(Runner):
    def reset(self, slots, idx, jobs):
        super().reset(slots, idx, jobs)
        sc = self.pool.call("scene", [() if w in idx else None for w in range(self.W)])
        for w in idx:
            s = slots[w]
            interest = [k for k in sc[w]["objects_of_interest"] if not any(c in k for c in CONTAINERS)]
            s.instructed = interest[0]
            s.dir = command(s.b0[s.named][:2] - s.b0[s.instructed][:2])
            s.cmd = words(s.dir)

    def _read(self, s):
        super()._read(s)
        s.d_true, s.d = s.d, 0.0          # the progress reward needs the target position: sparse reward only

    def wish(self, s, base):
        return self.args.s * s.dir

    def feats(self, s):
        f = np.zeros(OBS_DIM, np.float32)
        f[:2], f[2], f[3], f[4] = s.dir, self.args.s, s.k / 30.0, s.grip * 10.0
        return f


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sim-python", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--probe", default="rid/assets/pi0_libero_mapper.json")
    p.add_argument("--suite", default="libero_90")
    p.add_argument("--task-id", type=int, default=46)
    p.add_argument("--fixed-s", default="0.25,0.5,1.0", help="push strengths for the arms without RL")
    p.add_argument("--rl-arms", default="shift_dsrl,residual_rl")
    p.add_argument("--s", type=float, default=0.5, help="push strength (action units per step) of the RL arms")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--train-seeds", default="100-129")
    p.add_argument("--eval-seeds", default="140-169", help="final evaluation")
    p.add_argument("--train-eval-seeds", default="140-149", help="evaluations during training")
    p.add_argument("--n-targets", type=int, default=3)
    p.add_argument("--train-episodes", type=int, default=800)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--warmup", type=int, default=400)
    p.add_argument("--utd", type=int, default=1)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.97)
    p.add_argument("--b", type=float, default=1.0)
    p.add_argument("--b-res", type=float, default=0.13)
    p.add_argument("--u-max", type=float, default=1.0)
    p.add_argument("--max-push", type=float, default=8.0)
    p.add_argument("--max-chunks", type=int, default=30)
    p.add_argument("--lift-reward", type=float, default=10.0)
    p.add_argument("--rl-seed", type=int, default=0)
    p.add_argument("--max-t", type=int, default=320)
    p.add_argument("--num-steps", type=int, default=10)
    a = p.parse_args(sys.argv[1:] if argv is None else argv)

    def rng_list(x):
        lo, _, hi = x.partition("-")
        return list(range(int(lo), int(hi or lo) + 1))
    a.train_seed_list, a.final_seed_list = rng_list(a.train_seeds), rng_list(a.eval_seeds)
    a.train_eval_seed_list = rng_list(a.train_eval_seeds)
    a.s_list = [float(x) for x in a.fixed_s.split(",") if x]
    a.rl_list = [x for x in a.rl_arms.split(",") if x]
    a.seed = a.train_seed_list[0]
    return a


def has_tag(path, tag):
    return path.exists() and any(json.loads(l)["tag"] == tag for l in open(path))


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise SystemExit(f"{out}/summary.json exists; use a new --out")
    (out / "args.json").write_text(json.dumps(vars(args), indent=1, default=str))
    backend = Pi0LiberoBackend(args.checkpoint, args.workers, args.num_steps)
    mapper = NoiseMapper(calibrate(args.probe), backend.H, backend.internal_dim)
    pool = Pool(args, out, args.workers)
    try:
        lang = pool.info["language"]
        dec = Decoder(backend, lang)
        runner = DirRunner(pool, dec, backend, mapper, args)
        obs = pool.all("episode", args.seed)
        z = backend.sample_noise(np.random.default_rng(0), 1)
        det = float(np.max(np.abs(dec([obs[0]], z) - dec([obs[0]], z))))
        print(f"[direction_only] task {args.task_id} '{lang}'; same noise twice {det:.3g}", flush=True)
        # the commands the planner gives (per target), for the record
        sc = pool.call("scene", [()] + [None] * (runner.W - 1))[0]
        b0 = bodies_cm(sc)
        interest = [k for k in sc["objects_of_interest"] if not any(c in k for c in CONTAINERS)]
        others = sorted(k for k in b0 if k not in sc["objects_of_interest"] and not any(c in k for c in CONTAINERS))
        cmds = {n: dict(cmd=words(command(b0[n][:2] - b0[interest[0]][:2])),
                        dist_cm=round(float(np.linalg.norm(b0[n][:2] - b0[interest[0]][:2])), 1)) for n in others}
        print(f"[direction_only] commands (seed {args.seed}): {cmds}", flush=True)
        (out / "sanity.json").write_text(json.dumps(dict(determinism=det, commands=cmds)))

        # arms without RL: final seeds, every fixed strength
        args.eval_seed_list = args.final_seed_list
        jobs = [("pi0", None)] + [(arm, s) for s in args.s_list for arm in ("centre_only", "residual")]
        for arm, s in jobs:
            name = arm if s is None else f"{arm}_s{s:g}"
            adir = out / name
            adir.mkdir(exist_ok=True)
            if has_tag(adir / "eval.jsonl", "final"):
                continue
            args.s = s if s is not None else args.s
            impl = {"pi0": "pi0", "centre_only": "center_only", "residual": "residual_rl"}[arm]
            run_eval(runner, impl, None, args, adir / "eval.jsonl", "final", zero_actor=(arm == "residual"))
        # RL arms at the fixed guess --s
        s_rl = float(parse_args(argv).s)
        for arm in args.rl_list:
            args.s = s_rl
            adir = out / f"{arm}_s{s_rl:g}"
            adir.mkdir(exist_ok=True)
            if has_tag(adir / "eval.jsonl", "final"):
                print(f"[direction_only] {arm} done; skip", flush=True)
                continue
            for f in ("train.jsonl", "eval.jsonl"):
                (adir / f).unlink(missing_ok=True)
            print(f"[direction_only] ===== train {arm} (s = {s_rl})", flush=True)
            args.eval_seed_list = args.train_eval_seed_list
            agent = train(runner, arm, args, adir)
            args.eval_seed_list = args.final_seed_list
            run_eval(runner, arm, agent, args, adir / "eval.jsonl", "final")
    finally:
        pool.close()
    print("===== direction_only collect wrote", out, flush=True)


if __name__ == "__main__":
    main()
