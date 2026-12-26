"""avoiding_pi05: closed-loop rollouts of the D3IL-fine-tuned pi0.5 on D3IL Avoiding (fixed start, 24 possible routes).

Every re-plan: observation = scene camera image + state [desired xy, current xy]; the policy returns a chunk of
desired-position increments; the first --exec of them are applied cumulatively (desired += action, as in D3IL's
Avoiding_Sim). Noise for each re-plan comes from default_rng(seed). Records the route (D3IL's 9-bit mode encoding),
success, collision and the hand path.

    python -m experiments.multimodal_policies.avoiding_pi05.rollout --checkpoint .local/models/d3il/pi05_avoiding_bo1_s0_step7999 \
        --out runs/multimodal_policies/avoiding_pi05/routes/x --episodes 20 [--prompt ...] [--horizon 10] [--exec 5] [--no-discrete-state] [--wrist zeros]
"""

import argparse
import json
import os
from pathlib import Path
import pickle
import subprocess
import time

import numpy as np

D3IL_PY = os.environ.get("D3IL_PY", str(Path.home() / "miniforge3/envs/d3il/bin/python"))


class Sim:
    def __init__(self, out):
        env = dict(os.environ, MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", CUDA_VISIBLE_DEVICES="",
                   PYTHONPATH=str(Path(__file__).resolve().parents[3]))
        self.log = open(Path(out) / "simulator.log", "w")
        self.p = subprocess.Popen([D3IL_PY, "-u", "-m", "experiments.multimodal_policies.avoiding_pi05.sim_worker"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, env=env)
        self.call("setup")

    def call(self, cmd, *args):
        pickle.dump((cmd, args), self.p.stdin)
        self.p.stdin.flush()
        ok, res = pickle.load(self.p.stdout)
        if not ok:
            raise RuntimeError(res)
        return res

    def close(self):
        try:
            self.call("close")
        except Exception:
            pass
        self.p.terminate()
        self.log.close()


def mode_id(m):
    return int(np.asarray(m).astype(int).dot(1 << np.arange(len(m))))


def rollout(sim, pol, a, seed, video=False, keep_obs=False):
    r = sim.call("reset")
    rng = np.random.default_rng(seed)
    des, path, frames, t, last = r["des"].copy(), [r["c_pos"]], [r["image"]], 0, None
    chunks, obs_log = [], []
    while t < a.max_t:
        obs = {"observation/image": r["image"], "observation/state": np.concatenate([des, r["c_pos"]]).astype(np.float32),
               "prompt": a.prompt}
        noise = rng.standard_normal((a.horizon, 32)).astype(np.float32)
        act = pol.infer(obs, noise=noise)["actions"]
        chunks.append(dict(t=t, actions=np.asarray(act, np.float32), noise=noise if t == 0 else None))
        if keep_obs:
            obs_log.append(dict(t=t, image=r["image"], state=obs["observation/state"]))
        for k in range(min(a.exec, len(act))):
            des = des + act[k]
            r = sim.call("step", des)
            path.append(r["c_pos"])
            if video and t % 2 == 0:
                frames.append(r["image"])
            t += 1
            last = r
            if r["done"]:
                break
        if last is not None and last["done"]:
            break
    return dict(seed=seed, success=bool(last and last["success"]), collided=bool(last and last["collided"]),
                steps=t, mode=mode_id(last["mode"]) if last else 0, mode_bits=last["mode"].tolist() if last else None,
                path=np.array(path), chunks=chunks, obs=obs_log), frames


def save_arrays(out, recs):
    """paths (E, T, 2) NaN-padded; first chunk + its noise per episode; every chunk (E, C, H, 2); kept observations."""
    T = max(len(x["path"]) for x in recs)
    P = np.full((len(recs), T, 2), np.nan, np.float32)
    for i, x in enumerate(recs):
        P[i, :len(x["path"])] = x["path"]
    C = max(len(x["chunks"]) for x in recs)
    H = recs[0]["chunks"][0]["actions"].shape[0]
    A = np.full((len(recs), C, H, 2), np.nan, np.float32)
    for i, x in enumerate(recs):
        for j, c in enumerate(x["chunks"]):
            A[i, j, :len(c["actions"])] = c["actions"]
    Z0 = np.stack([x["chunks"][0]["noise"] for x in recs])
    np.savez_compressed(Path(out) / "arrays.npz", paths=P, chunks=A, noise0=Z0,
                        success=np.array([x["success"] for x in recs]), mode=np.array([x["mode"] for x in recs]))
    kept = [(i, o) for i, x in enumerate(recs) for o in x["obs"]]
    if kept:
        np.savez_compressed(Path(out) / "obs.npz", episode=np.array([i for i, _ in kept]),
                            t=np.array([o["t"] for _, o in kept]), image=np.stack([o["image"] for _, o in kept]),
                            state=np.stack([o["state"] for _, o in kept]))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--prompt", default="avoid the obstacles and reach the goal")
    p.add_argument("--horizon", type=int, default=10)
    p.add_argument("--exec", type=int, default=5)
    p.add_argument("--no-discrete-state", action="store_true")
    p.add_argument("--wrist", default="zeros")
    p.add_argument("--max-t", type=int, default=250)
    p.add_argument("--videos", type=int, default=2)
    p.add_argument("--save-obs", type=int, default=0, help="keep the observation at every re-plan for the first N episodes")
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "episodes.json").exists():
        raise SystemExit(f"{out}/episodes.json exists; use a new --out")
    from experiments.multimodal_policies.avoiding_pi05.policy import load
    pol, _ = load(a.checkpoint, a.horizon, not a.no_discrete_state, a.wrist)
    sim = Sim(out)
    recs, t0 = [], time.monotonic()
    try:
        for ep in range(a.episodes):
            r, frames = rollout(sim, pol, a, a.seed + ep, ep < a.videos, ep < a.save_obs)
            recs.append(r)
            if frames:
                import imageio
                imageio.mimsave(out / f"ep{a.seed + ep:03d}_{'ok' if r['success'] else 'fail'}.gif", frames, duration=0.1)
            print(f"[avoiding_pi05] ep {a.seed + ep}: success={r['success']} collided={r['collided']} steps={r['steps']} "
                  f"mode={r['mode']} {time.monotonic() - t0:.0f}s", flush=True)
            json.dump(dict(args=vars(a), completed=ep == a.episodes - 1,
                           episodes=[{k: v for k, v in x.items() if k not in ("path", "chunks", "obs")} for x in recs]),
                      open(out / "episodes.json", "w"), indent=1)
            save_arrays(out, recs)
    finally:
        sim.close()
    s = np.mean([x["success"] for x in recs])
    modes = [x["mode"] for x in recs if x["success"]]
    print(f"[avoiding_pi05] DONE success {s:.2f} distinct routes among successes {len(set(modes))}", flush=True)


if __name__ == "__main__":
    main()
