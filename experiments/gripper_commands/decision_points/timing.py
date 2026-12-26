"""decision_points follow-up (GPU, pi0-LIBERO, offline on the jacobian states): when the gripper noise is pushed, does the gripper
switch move in time (the same grasp sequence earlier / later), or does the push create / cancel switches?

At every decision_points gripper decision point, all 32 saved noises are decoded with the decision_points / scripted_command gripper push
(noise dim 6 += alpha * s * grip_noise on every row; s = +1 toward closing, -1 toward opening), alpha in ALPHAS, both
toward the switch ("earlier") and away from it ("later"). The full 50-step chunk is kept.

    python -m experiments.gripper_commands.decision_points.timing --checkpoint .local/models/pi0-libero --out runs/gripper_commands/decision_points/timing
Output <out>/raw.npz: G (S, 1 + 2*len(ALPHAS), 32, 50) gripper commands, P (S, ..., 32, 51, 3) hand path in cm from the
start (vlm_planner mapper, cumulative), cur_closed (S,), state index, plus sanity.json.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from rid.pi0_libero import Pi0LiberoBackend
from rid.mapper import NoiseMapper, calibrate
from experiments.noise_action_map.jacobian.trigger import features, two_means
from experiments.gripper_commands.decision_points.collect import H_EXEC, cluster_space, load_states

ALPHAS = (0.1, 0.2, 0.35, 0.5, 1.0)


def hand_path(mapper, A):
    """A (H, 7) env actions -> (H+1, 3) cumulative hand displacement in cm (vlm_planner mapper, per step)."""
    steps = np.array([[mapper.predicted_motion(A[t:t + 1])[ax] for ax in ("x", "y", "z")] for t in range(len(A))])
    return np.concatenate([np.zeros((1, 3)), np.cumsum(steps, 0)])


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--collect", default="runs/noise_action_map/jacobian/collect")
    p.add_argument("--probe", default="rid/assets/pi0_libero_mapper.json")
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "raw.npz").exists():
        raise SystemExit(f"{out}/raw.npz exists; use a new --out")
    calib = calibrate(a.probe)
    states = load_states(a.collect)
    be = Pi0LiberoBackend(a.checkpoint, a.batch)
    mapper = NoiseMapper(calib, be.H, be.internal_dim)
    # decision_points's gripper decision points: choice states whose two modes differ in the gripper sign
    cand = []
    for i, st in enumerate(states):
        f, _ = features(mapper, st["acts"])
        if not f["choice"]:
            continue
        A0 = np.clip(st["acts"], -1, 1)
        lab, _ = two_means(cluster_space(mapper, A0))
        G = np.sign(A0[:, :H_EXEC, 6].mean(1))
        if len({np.sign(G[lab == k].mean()) for k in (0, 1) if (lab == k).any()}) > 1:
            cand.append(i)
    if a.limit:
        cand = cand[:a.limit]
    print(f"[decision_points] {len(cand)} gripper decision points", flush=True)
    gn = float(calib["grip_noise"])
    nc = 1 + 2 * len(ALPHAS)
    Gs, Ps, cur, sanity = [], [], [], dict(determinism=None, redecode_err=[])
    t0 = time.monotonic()
    for n, i in enumerate(cand):
        st = states[i]
        ctx = be.context({"observation/image": st["front"], "observation/wrist_image": st["wrist"],
                          "observation/state": st["state"], "prompt": st["s"]["language"]})
        closed = (st["s"]["last_grip"] or -1) > 0
        s_sw = -1.0 if closed else 1.0
        Z = st["z"]
        Zs = [Z]
        for sgn in (s_sw, -s_sw):
            for al in ALPHAS:
                z = Z.copy()
                z[:, :, 6] += sgn * al * gn
                Zs.append(z)
        Zs = np.concatenate(Zs)
        X = be.denoise(ctx, Zs)
        if n == 0:
            sanity["determinism"] = float(np.abs(be.denoise(ctx, Zs[:a.batch]) - X[:a.batch]).max())
        A = np.clip(np.stack([be.to_env(x, ctx.state) for x in X]), -1, 1).reshape(nc, len(Z), be.H, -1)
        sanity["redecode_err"].append(float(np.abs(A[0, :, :H_EXEC] - np.clip(st["acts"][:, :H_EXEC], -1, 1)).max()))
        Gs.append(A[..., 6].astype(np.float32))
        Ps.append(np.stack([[hand_path(mapper, A[c, k]) for k in range(len(Z))] for c in range(nc)]).astype(np.float32))
        cur.append(closed)
        print(f"[decision_points] {n + 1}/{len(cand)} state {i} {'closed' if closed else 'open'} {time.monotonic() - t0:.0f}s", flush=True)
    np.savez_compressed(out / "raw.npz", G=np.stack(Gs), P=np.stack(Ps), cur_closed=np.array(cur), state=np.array(cand),
                        alphas=np.array(ALPHAS), grip_noise=gn)
    sanity["redecode_err_max"] = float(np.max(sanity.pop("redecode_err")))
    sanity.update(n=len(cand), elapsed_s=time.monotonic() - t0)
    json.dump(sanity, open(out / "sanity.json", "w"), indent=2)
    print(f"[decision_points] DONE {sanity}", flush=True)


if __name__ == "__main__":
    main()
