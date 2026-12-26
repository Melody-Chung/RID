"""primitives phase 1: collect pi0's own sample distribution along episodes, for extracting
"primitive" (meta-action) noises such as approach / descend / grasp / lift / carry / release.

At every chunk boundary (every executed segment, ~8 steps) we decode K noises z ~ N(0, I) in one
batched call and store (z, decoded env-action chunk) plus the simulator geometry. Sample 0 is the
one the driver actually uses, so the episode itself is unchanged by the recording.

Drivers (--drivers):
  oracle  the validated geometric oracle of the vlm_planner stress test (direct residual, no planner error):
          covers every phase (approach, descend, grasp, lift, carry, lower, release; or push for
          contact tasks); its current target / gripper intent is stored as a weak label
  pi0     pi0 alone, 8-step segments: pi0's natural states, including its failures
Outputs per task: <driver>_ep<seed>.npz with
  z        (N, K, H, D) float16   the noises
  actions  (N, K, H, 7) float32   decoded env actions
  and states.jsonl (one line per state: task, driver, seed, t, hand, eef quat, gripper, last executed
  gripper command, all object positions, articulated joints of the objects of interest, oracle intent).
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from rid.pi0_libero import Pi0LiberoBackend
from rid.probe import Simulator, execute_traj, policy_obs
from rid.mapper import NoiseMapper, calibrate
from experiments.planner_steering.vlm_planner.rollout import parse_args as rollout_args
from experiments.planner_steering.vlm_planner.stress import OracleEpisode, SEG


def parse_args(argv=None):
    import sys
    p = argparse.ArgumentParser()
    p.add_argument("--drivers", default="oracle,pi0")
    p.add_argument("--k", type=int, default=32, help="pi0 samples per state")
    extra, rest = p.parse_known_args(sys.argv[1:] if argv is None else argv)
    args = rollout_args(rest + ["--planner", "none", "--steer", "direct"])
    args.drivers = [d for d in extra.drivers.split(",") if d]
    args.k = extra.k
    # stress.OracleEpisode reads these
    args.arm, args.radius, args.lam, args.k_samples, args.max_attempts = "direct", 2.0, 0.5, 1, 3
    return args


class Collector(OracleEpisode):
    def __init__(self, env, backend, mapper, args, seed, driver, task):
        super().__init__(env, backend, mapper, args, seed, 0.0)
        self.driver, self.task = driver, task
        self.Z, self.A, self.states = [], [], []
        self._intent = None

    def act(self, obs, target, grip, n=SEG):
        self._intent = dict(target=np.asarray(target).tolist(), grip=grip, phase_index=self.decisions)
        return super().act(obs, target, grip, n)

    def observe(self, obs):
        ctx = self.backend.context(policy_obs(obs, self.language))
        Z = self.backend.sample_noise(self.rng, self.args.k)                 # (K, H, D)
        internal = self.backend.denoise(ctx, Z)
        A = np.stack([self.backend.to_env(a, ctx.state) for a in internal])  # (K, H, 7)
        s = self.env.call("scene")
        q = np.asarray(obs["robot0_gripper_qpos"], np.float64)
        self.states.append(dict(
            task=self.task, driver=self.driver, seed=self.seed, t=self.t, language=self.language,
            hand=(np.asarray(obs["robot0_eef_pos"]) * 100).tolist(), eef_quat=np.asarray(obs["robot0_eef_quat"]).tolist(),
            gripper_width=float(q[0] - q[1]) if q.size >= 2 else float(q[0]), last_grip=self.last_grip,
            objects={k: (np.asarray(v) * 100).tolist() for k, v in s["bodies"].items()},
            parts={k: (np.asarray(v) * 100).tolist() for k, v in s["handle_sites"].items()},
            interest=s["objects_of_interest"],
            joints={k: dict(qpos=v["qpos"], body=v["body"]) for k, v in s["joints"].items()},
            intent=self._intent if self.driver == "oracle" else None))
        self.Z.append(Z.astype(np.float16))
        self.A.append(A.astype(np.float32))
        return ctx, Z[0], A[0]

    def run_pi0(self):
        obs = self.env.call("episode", self.seed)
        t, success = 0, False
        while t < self.args.max_t and not success:
            self.t = t
            ctx, z, base = self.observe(obs)
            n = min(SEG, self.args.max_t - t)
            obs, images, _ = execute_traj(self.env, base[:n], True)
            self.last_grip = float(base[n - 1, 6])
            t += n
            success = bool(self.env.check_success())
        return dict(seed=self.seed, success=success, steps=t)


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    backend = Pi0LiberoBackend(args.checkpoint, args.batch, args.num_steps)
    mapper = NoiseMapper(calibrate(args.probe), backend.H, backend.internal_dim, args.max_units, args.max_seg_steps)
    checked = False
    for task in args.task_list:
        args.task_id = task
        tdir = out / f"{args.suite}_{task}"
        tdir.mkdir(exist_ok=True)
        env = Simulator(args, tdir)
        try:
            if not checked:
                obs = env.call("episode", args.seed)
                backend.check_sampler(backend.context(policy_obs(obs, env.info["language"])))
                checked = True
            for driver in args.drivers:
                for ep in range(args.episodes):
                    seed = args.seed + ep
                    t0 = time.monotonic()
                    col = Collector(env, backend, mapper, args, seed, driver, task)
                    res = col.run() if driver == "oracle" else col.run_pi0()
                    np.savez_compressed(tdir / f"{driver}_ep{seed}.npz", z=np.stack(col.Z), actions=np.stack(col.A))
                    with open(tdir / "states.jsonl", "a") as f:
                        for st in col.states:
                            f.write(json.dumps(st, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
                    with open(tdir / "episodes.jsonl", "a") as f:
                        f.write(json.dumps(dict(driver=driver, seed=seed, success=res["success"], steps=res["steps"],
                                                states=len(col.states))) + "\n")
                    print(f"[collect] task={task} driver={driver} seed={seed}: success={res['success']} "
                          f"steps={res['steps']} states={len(col.states)} {time.monotonic() - t0:.0f}s", flush=True)
        finally:
            env.close()
    print("[collect] done")


if __name__ == "__main__":
    main()
