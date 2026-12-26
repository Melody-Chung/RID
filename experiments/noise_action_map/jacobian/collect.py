"""jacobian collection: the noise -> action Jacobian and pi0's sample spread at every chunk boundary, with the
scene geometry, so both can be split by phase (free motion / near contact / grasp / carry / place).

Built on the primitives collector (oracle-driven and pi0-alone episodes, K pi0 samples per state). Added per state:
  J_small, J_big  finite-difference Jacobian of pi0's INTERNAL (normalized) action chunk w.r.t. the noise:
                  inputs  = noise rows 0..R_IN-1, dims 0-6  (the executed block)
                  outputs = action rows 0..R_OUT-1, dims 0-6
                  J[i, r, d] = (decode(z0 + h e_i)[r, d] - decode(z0)[r, d]) / h, h = 0.5 (local) and 2.0 (large);
                  their difference measures non-linearity
  front, wrist, state   the observation (so a state can be re-decoded later)
  oracle need     (oracle driver) the oracle's wanted 8-step displacement, pi0's predicted one, and pi0's gripper
                  vs the oracle's gripper intent
Outputs per task dir: <driver>_ep<seed>.npz with z, actions (K samples), J_small, J_big, front, wrist, state; and
states.jsonl (primitives fields + 'need').
"""

import json
from pathlib import Path
import time

import numpy as np

from rid.pi0_libero import Pi0LiberoBackend
from rid.probe import Simulator, policy_obs
from rid.mapper import NoiseMapper, calibrate
from experiments.policy_modes.primitives.collect import Collector, parse_args

R_IN, R_OUT, DIMS = 10, 16, 7
STEPS = (0.5, 2.0)   # h=0.1 is below the bf16 rounding floor (smoke: off-diagonal floor ~0.11 vs ~0.02 at h=1)


class JacCollector(Collector):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.J = {h: [] for h in STEPS}
        self.front, self.wrist, self.state = [], [], []

    def observe(self, obs):
        ctx, z0, a0 = super().observe(obs)
        b = self.backend
        rows = [z0]
        for h in STEPS:
            for r in range(R_IN):
                for d in range(DIMS):
                    z = z0.copy()
                    z[r, d] += h
                    rows.append(z)
        X = b.denoise(ctx, np.stack(rows))[:, :R_OUT, :DIMS]
        n = R_IN * DIMS
        for k, h in enumerate(STEPS):
            J = (X[1 + k * n:1 + (k + 1) * n] - X[0][None]) / h
            self.J[h].append(J.astype(np.float16))
        po = policy_obs(obs, self.language)
        self.front.append(np.asarray(po["observation/image"], np.uint8))
        self.wrist.append(np.asarray(po["observation/wrist_image"], np.uint8))
        self.state.append(np.asarray(po["observation/state"], np.float32))
        return ctx, z0, a0

    def wanted_offsets(self, hand, target, base, n):
        d, off = super().wanted_offsets(hand, target, base, n)
        pm = self.mapper.predicted_motion(base[:n])
        self.states[-1]["need"] = dict(want=np.asarray(d).tolist(), pred=[pm["x"], pm["y"], pm["z"]],
                                       off=[off["x"], off["y"], off["z"]], pi0_grip=float(base[:n, 6].mean()),
                                       intent_grip=self._intent["grip"] if self._intent else None)
        return d, off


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
                    col = JacCollector(env, backend, mapper, args, seed, driver, task)
                    res = col.run() if driver == "oracle" else col.run_pi0()
                    m = len(col.state)
                    np.savez_compressed(tdir / f"{driver}_ep{seed}.npz", z=np.stack(col.Z[:m]), actions=np.stack(col.A[:m]),
                                        J_small=np.stack(col.J[STEPS[0]][:m]), J_big=np.stack(col.J[STEPS[1]][:m]),
                                        front=np.stack(col.front), wrist=np.stack(col.wrist), state=np.stack(col.state))
                    with open(tdir / "states.jsonl", "a") as f:
                        for st in col.states[:m]:
                            f.write(json.dumps(st, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
                    with open(tdir / "episodes.jsonl", "a") as f:
                        f.write(json.dumps(dict(driver=driver, seed=seed, success=res["success"], steps=res["steps"],
                                                states=m)) + "\n")
                    print(f"[jacobian] task={task} driver={driver} seed={seed}: success={res['success']} "
                          f"steps={res['steps']} states={m} {time.monotonic() - t0:.0f}s", flush=True)
        finally:
            env.close()
    print("[jacobian] done", flush=True)


if __name__ == "__main__":
    main()
