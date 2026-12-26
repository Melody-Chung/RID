"""truncated_noise S1 (GPU, offline on jacobian states): how far does a half-space truncated noise move the hand toward the
target, does the action stay pi0's, and how typical is the noise.

    python -m experiments.planner_steering.truncated_noise.calib --checkpoint .local/models/pi0-libero --out runs/planner_steering/truncated_noise/calib
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from rid.pi0_libero import Pi0LiberoBackend
from rid.mapper import NoiseMapper, calibrate
from experiments.policy_modes.primitives.analyze import disp
from experiments.noise_action_map.jacobian.trigger import features, geometry
from experiments.gripper_commands.decision_points.collect import load_states
from experiments.planner_steering.truncated_noise.common import noise_dir, truncated, typ

CS = (None, 2.0, 3.0, 4.0, 5.0)
C_MAIN = 4.0
K = 16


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
    if (out / "calib.json").exists():
        raise SystemExit(f"{out}/calib.json exists; use a new --out")
    be = Pi0LiberoBackend(a.checkpoint, a.batch)
    calib = calibrate(a.probe)
    mapper = NoiseMapper(calib, be.H, be.internal_dim)
    states = load_states(a.collect)
    idx = np.arange(len(states)) if not a.limit else np.linspace(0, len(states) - 1, a.limit).round().astype(int)
    rng = np.random.default_rng(0)
    R = {k: [] for k in ("prog", "near", "typ", "choice", "holding", "dist")}
    t0 = time.monotonic()
    for n_done, i in enumerate(idx):
        st = states[i]
        s = st["s"]
        hand, obj, cont, holding = geometry(s)
        target = (cont + [0, 0, 16.0]) if (holding and cont is not None) else (obj + [0, 0, 3.0])
        w = target - hand
        dist = float(np.linalg.norm(w))
        w = w / (dist + 1e-9)
        v = noise_dir(mapper, w, be.H, be.internal_dim)
        ctx = be.context({"observation/image": st["front"], "observation/wrist_image": st["wrist"],
                          "observation/state": st["state"], "prompt": s["language"]})
        Z = np.concatenate([truncated(rng, v, c, K) for c in CS])
        A = np.clip(np.stack([be.to_env(x, ctx.state) for x in be.denoise(ctx, Z)]), -1, 1).reshape(len(CS), K, be.H, -1)
        D = np.stack([[disp(mapper, a8, 8) for a8 in Ac] for Ac in A])           # (C, K, 3)
        prog = D @ w
        flat = A[:, :, :8, :7].reshape(len(CS), K, -1)
        ref = flat[0]
        pd = np.linalg.norm(ref[:, None] - ref[None], axis=-1)
        med_pair = np.median(pd[np.triu_indices(K, 1)])
        near = np.zeros((len(CS), K))
        for ci in range(len(CS)):
            dd = np.linalg.norm(flat[ci][:, None] - ref[None], axis=-1)
            if ci == 0:
                dd[np.eye(K, dtype=bool)] = np.inf
            near[ci] = dd.min(1) / med_pair
        R["prog"].append(prog)
        R["near"].append(near)
        R["typ"].append(np.array([[typ(z) for z in Z[ci * K:(ci + 1) * K]] for ci in range(len(CS))]))
        R["choice"].append(bool(features(mapper, A[0])[0]["choice"]))
        R["holding"].append(bool(holding))
        R["dist"].append(dist)
        if n_done % 25 == 0:
            el = time.monotonic() - t0
            print(f"[truncated_noise] {n_done + 1}/{len(idx)} progress gain vs plain (cm): "
                  f"{np.round(np.median(prog, 1) - np.median(prog[0]), 2)} {el:.0f}s", flush=True)
    R = {k: np.asarray(v) for k, v in R.items()}
    np.savez_compressed(out / "raw.npz", **R, cs=np.array([np.nan if c is None else c for c in CS]))
    gain = np.median(R["prog"], 2) - np.median(R["prog"][:, :1], 2)                 # (N, C)
    thr = np.percentile(R["near"][:, 0], 95, axis=1)                                 # per-state on-manifold threshold
    on = (R["near"] <= thr[:, None, None]).mean(2)                                   # (N, C)
    groups = dict(all=np.ones(len(gain), bool), free=~R["choice"] & ~R["holding"], decision=R["choice"],
                  holding=R["holding"])
    table = {}
    for g, m in groups.items():
        table[g] = dict(n=int(m.sum()), **{
            ("plain" if c is None else f"c{c:g}"): dict(progress_gain_cm=float(np.median(gain[m, k])),
                                                       on_pi0=float(np.mean(on[m, k])),
                                                       typ=float(np.median(R["typ"][m, k])))
            for k, c in enumerate(CS)})
    k_main = CS.index(C_MAIN)
    matched_cm = float(np.median(gain[groups["free"], k_main]))
    res = dict(c_main=C_MAIN, matched_progress_cm_per_8_steps=matched_cm, table=table, n_states=int(len(gain)))
    (out / "calib.json").write_text(json.dumps(res, indent=2) + "\n")
    md = ["# truncated_noise S1: half-space truncated noise on jacobian states", "",
          "Progress = extra 8-step hand displacement toward the target vs plain N(0, I) samples (cm, median over states of "
          "the per-state median); on pi0 = share of samples as close to one of pi0's plain samples as plain samples are to "
          "each other (95th pct); |z|²/n over the action block (prior 1 ± 0.076).", "",
          "| group | n | " + " | ".join(("plain" if c is None else f"c = {c:g}") for c in CS) + " |",
          "|---|---:|" + "---|" * len(CS)]
    for g, row in table.items():
        cells = [f"{row[('plain' if c is None else f'c{c:g}')]['progress_gain_cm']:+.2f} cm, "
                 f"{row[('plain' if c is None else f'c{c:g}')]['on_pi0']:.2f}, "
                 f"{row[('plain' if c is None else f'c{c:g}')]['typ']:.3f}" for c in CS]
        md.append(f"| {g} | {row['n']} | " + " | ".join(cells) + " |")
    md += ["", f"Matched residual for the closed loop: {matched_cm:.2f} cm per 8 steps (free space, c = {C_MAIN:g})."]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print("===== truncated_noise calib wrote", flush=True)


if __name__ == "__main__":
    main()
