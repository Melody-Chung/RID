"""Closed-loop rollouts of pi0 / pi0.5 (LIBERO checkpoints) on LIBERO-10 task 8, "put both moka pots on the stove":
which pot does the policy pick up first? (The 50 human demos always take moka_pot_2 first, the one next to the stove;
see moka_order.py.)

Standard OpenPI evaluation (exec 5 actions per re-plan, max 520 steps, init state = seed % 50, noise from
default_rng(seed + 1000 * noise_seed)). After every re-plan the world positions of both pots are read from the
simulator ("scene"); the first pot lifted > 3 cm above its start is "first".

    bash scripts/launch.sh  (PI0_EXPERIMENT_MODULE=experiments.policy_modes.subtask_order.moka_rollout)
        --checkpoint .local/models/pi0-libero --out runs/policy_modes/subtask_order/moka_rollout/pi0 --episodes 50
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from rid.pi0_libero import Pi0LiberoBackend
from rid.probe import Simulator, execute_traj, policy_obs
from rid.recording import _write_video

POTS = ("moka_pot_1", "moka_pot_2")   # bddl: _1 starts in the "right" region, _2 in the "left" one (next to the stove)
LIFT = 0.03


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sim-python", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--suite", default="libero_10")
    p.add_argument("--task-id", type=int, default=8)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--noise-seeds", type=int, default=1, help="rollouts per init state with different noise")
    p.add_argument("--exec-steps", type=int, default=5)
    p.add_argument("--max-t", type=int, default=520)
    p.add_argument("--num-steps", type=int, default=10)
    p.add_argument("--save-videos", type=int, default=4)
    return p.parse_args(argv)


def pot_pos(env):
    b = env.call("scene")["bodies"]
    return np.stack([np.asarray(b[k], np.float64) for k in POTS])


def rollout(env, backend, prompt, seed, noise_seed, a, video):
    obs = env.call("episode", seed)
    rng = np.random.default_rng(seed + 1000 * noise_seed)
    pots, ee, frames, t, success = [pot_pos(env)], [], [], 0, False
    while t < a.max_t:
        ctx = backend.context(policy_obs(obs, prompt))
        z = backend.sample_noise(rng)[0]
        actions = backend.to_env(backend.denoise(ctx, z[None])[0], ctx.state)
        obs, images, rows = execute_traj(env, actions[:a.exec_steps], video)
        frames.extend(images[::2])
        ee.append(rows)
        pots.append(pot_pos(env))
        t += a.exec_steps
        if env.check_success():
            success = True
            break
    pots = np.stack(pots)                                   # (chunks + 1, 2, 3), after each re-plan
    lift = [np.flatnonzero(pots[:, j, 2] > pots[0, j, 2] + LIFT) for j in range(2)]
    t_lift = [int(l[0]) * a.exec_steps if len(l) else None for l in lift]
    first = None
    if any(x is not None for x in t_lift):
        first = min((x, POTS[j]) for j, x in enumerate(t_lift) if x is not None)[1]
        if t_lift[0] is not None and t_lift[0] == t_lift[1]:
            first = "both"
    return dict(seed=seed, noise_seed=noise_seed, success=success, steps=t, first=first, t_lift=t_lift,
                pots=pots, ee=np.concatenate(ee)), frames


def main(argv=None):
    a = parse_args(argv)
    out = Path(a.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "episodes.json").exists():
        raise FileExistsError(f"{out}/episodes.json exists; use a new --out")
    env = Simulator(a, out)
    recs, started = [], time.monotonic()
    try:
        info = env.info
        print(f"[moka] task {a.suite}/{a.task_id}: {info['name']} | '{info['language']}'", flush=True)
        if "moka" not in info["name"]:
            raise SystemExit("not the moka pot task")
        backend = Pi0LiberoBackend(a.checkpoint, 1, a.num_steps)
        backend.check_sampler(backend.context(policy_obs(env.call("episode", a.seed), info["language"])))
        n = 0
        for ep in range(a.episodes):
            for ns in range(a.noise_seeds):
                seed = a.seed + ep
                t0 = time.monotonic()
                r, frames = rollout(env, backend, info["language"], seed, ns, a, n < a.save_videos)
                if frames:
                    _write_video(str(out / f"ep{seed:02d}_n{ns}_{'success' if r['success'] else 'fail'}.gif"), [frames])
                recs.append(r)
                n += 1
                print(f"[moka] ep {seed} noise {ns}: first={r['first']} lift={r['t_lift']} success={r['success']} "
                      f"steps={r['steps']} {time.monotonic() - t0:.0f}s", flush=True)
                save(out, recs, a, info, started, False)
        save(out, recs, a, info, started, True)
    finally:
        env.close()
    print(f"[moka] ROLLOUT DONE {out}", flush=True)


def save(out, recs, a, info, started, completed):
    rows = [{k: v for k, v in r.items() if k not in ("pots", "ee")} for r in recs]
    json.dump(dict(args=vars(a), task=info["name"], language=info["language"], checkpoint=a.checkpoint,
                   completed=completed, elapsed_s=time.monotonic() - started, episodes=rows),
              open(out / "episodes.json", "w"), indent=1)
    C = max(len(r["pots"]) for r in recs)
    P = np.full((len(recs), C, 2, 3), np.nan, np.float32)
    for i, r in enumerate(recs):
        P[i, :len(r["pots"])] = r["pots"]
    T = max(len(r["ee"]) for r in recs)
    EE = np.full((len(recs), T, 8), np.nan, np.float32)   # per step: eef pos (robot base frame), quat, gripper width
    for i, r in enumerate(recs):
        EE[i, :len(r["ee"])] = r["ee"]
    np.savez_compressed(out / "pots.npz", pots=P, ee=EE, seed=np.array([r["seed"] for r in recs]),
                        noise_seed=np.array([r["noise_seed"] for r in recs]))


if __name__ == "__main__":
    main()
