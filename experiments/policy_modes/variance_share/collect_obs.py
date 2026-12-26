"""variance_share S0: observations from TRAINED tasks. pi0 alone on libero_10 tasks 0, 1, 7, 8 (3 seeds each), observation saved at
every 8-step re-plan, then 30 states per task kept (evenly spaced over the pooled states of that task).

    launch experiments.policy_modes.variance_share.collect_obs --checkpoint .local/models/pi0-libero --out runs/policy_modes/variance_share/obs
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from rid.pi0_libero import Pi0LiberoBackend
from rid.probe import Simulator, execute_traj, policy_obs

SEG = 8


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sim-python", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--suite", default="libero_10")
    p.add_argument("--task-ids", default="0,1,7,8")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--max-t", type=int, default=520)
    p.add_argument("--per-task", type=int, default=30)
    p.add_argument("--num-steps", type=int, default=10)
    a = p.parse_args(sys.argv[1:] if argv is None else argv)
    a.task_list = [int(x) for x in a.task_ids.split(",")]
    a.task_id = a.task_list[0]
    return a


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    b = Pi0LiberoBackend(args.checkpoint, 1, args.num_steps)
    keep = dict(front=[], wrist=[], state=[], prompt=[], episode=[], t=[])
    log = []
    for task in args.task_list:
        args.task_id = task
        tdir = out / f"{args.suite}_{task}"
        tdir.mkdir(exist_ok=True)
        env = Simulator(args, tdir)
        pool = []
        try:
            lang = env.info["language"]
            for ep in range(args.episodes):
                seed, t0 = args.seed + ep, time.monotonic()
                obs = env.call("episode", seed)
                rng = np.random.default_rng(1000 * seed)          # subtask_order's stream 0
                t, ok = 0, False
                while t < args.max_t and not ok:
                    po = policy_obs(obs, lang)
                    pool.append(dict(front=np.asarray(po["observation/image"], np.uint8), t=t, prompt=lang,
                                     wrist=np.asarray(po["observation/wrist_image"], np.uint8),
                                     state=np.asarray(po["observation/state"], np.float32),
                                     episode=f"{args.suite}_{task}/pi0_ep{seed}"))
                    ctx = b.context(po)
                    a = b.to_env(b.denoise(ctx, b.sample_noise(rng, 1))[0], ctx.state)
                    obs, _, _ = execute_traj(env, a[:SEG], False)
                    t += SEG
                    ok = bool(env.check_success())
                log.append(dict(task=task, seed=seed, success=ok, steps=t))
                print(f"[variance_share] task={task} seed={seed} success={ok} steps={t} {time.monotonic() - t0:.0f}s", flush=True)
        finally:
            env.close()
        for i in np.linspace(0, len(pool) - 1, min(args.per_task, len(pool))).round().astype(int):
            for k in keep:
                keep[k].append(pool[i][k])
    np.savez_compressed(out / "trained_states.npz", **{k: np.stack(v) if k in ("front", "wrist", "state") else np.array(v)
                                                       for k, v in keep.items()})
    (out / "episodes.json").write_text(json.dumps(log, indent=1))
    print(f"===== OBS DONE {len(keep['t'])} states, success {sum(r['success'] for r in log)}/{len(log)}", flush=True)


if __name__ == "__main__":
    main()
