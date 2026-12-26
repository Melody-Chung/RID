"""mode_commitment revision arms on the steer states of a finished collection (GPU, small):
  C7 naive@k   push x_k's executed block along the action-space mode difference (mu_B - mu_A of the final chunks),
               scaled by c * |mu_B - mu_A|: the action residual written into noise coordinates, no probe fitting.
  T-xfer@0     (gripper modes only) push z along a gripper direction pooled from the OTHER dev states (leave-one-out),
               oriented by the requested gripper command: zero per-state discovery cost.
Usage: python -m experiments.policy_modes.mode_commitment.revise --model pi05_droid --split dev
Writes runs/policy_modes/mode_commitment/<model>/<split>_rev/s<idx>.npz
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from experiments.policy_modes.mode_commitment.common import MODELS, R_EXEC, ROOT, Displacer, Maha, Modes, jerk, load_states

CS = np.array([0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0], np.float32)
ALPHAS = np.array([0.5, 1, 1.5, 2, 3, 4, 6, 8], np.float32)
KS = (0, 3, 5)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--split", default="dev")
    p.add_argument("--dir-split", default="dev", help="split whose gripper states build the pooled direction")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--out", default="")
    p.add_argument("--max-states", type=int, default=0)
    p.add_argument("--max-bases", type=int, default=0)
    a = p.parse_args()
    config, ckpt, data, U = MODELS[a.model]
    src = ROOT / f"runs/policy_modes/mode_commitment/{a.model}/{a.split}"
    out = Path(a.out) if a.out else ROOT / f"runs/policy_modes/mode_commitment/{a.model}/{a.split}_rev"
    out.mkdir(parents=True, exist_ok=True)
    metas = [json.load(open(f)) for f in sorted(glob.glob(f"{src}/s*.json"))]
    steer = [m for m in metas if m["steer"]]
    if a.max_states:
        steer = steer[:a.max_states]
    # pooled gripper direction per state (z executed block, k = 0): mean z | gripper closed - mean z | open
    gdirs = {}
    for f in sorted(glob.glob(str(ROOT / f"runs/policy_modes/mode_commitment/{a.model}/{a.dir_split}/s*.npz"))):
        z = np.load(f)
        g = z["g"]
        if min((g > 0).sum(), (g <= 0).sum()) >= 8:
            x0 = z["xe"][0].astype(np.float64)
            gdirs[f] = x0[g > 0].mean(0) - x0[g <= 0].mean(0)
    states = load_states(data)
    disp = Displacer(data)
    from experiments.policy_modes.mode_commitment.engine import Engine
    eng = Engine(config, ckpt, batch=a.batch)
    K, H, D = eng.K, eng.H, eng.D
    print(f"[rev] {a.model} {a.split}: {len(steer)} steer states, {len(gdirs)} states with a gripper split", flush=True)
    for m in steer:
        if not (src / f"s{m['state']:03d}.npz").exists():
            continue
        s = m["state"]
        fo = out / f"s{s:03d}.npz"
        if fo.exists():
            continue
        z = np.load(src / f"s{s:03d}.npz")
        Dd, g, lab_saved = z["D"], z["g"], z["lab"]
        modes = Modes(Dd, g)
        mism = int((modes.labels != lab_saved).sum())
        if mism:
            print(f"[rev] warning s{s:03d}: {mism} labels differ from the collection (float16/32 round-off)", flush=True)
        lab = lab_saved.astype(int)
        xeK = z["xe"][K].astype(np.float64)
        N = len(lab)
        eng.set_obs(states[s]["obs"])
        rng = np.random.default_rng(100_000 * K + s)
        Z = rng.standard_normal((N, H, D)).astype(np.float32)
        bases, srcl = z["bases"], z["src"]
        if a.max_bases:
            keep = np.r_[0, len(bases) - 1][:a.max_bases]
            bases, srcl = bases[keep], srcl[keep]
        tgt = 1 - srcl
        xs = eng.trajectories(Z[bases])                          # (K+1, nb, H, D)
        mahaK = [Maha(xeK[lab == c]) if (lab == c).sum() > 10 else None for c in (0, 1)]
        jref = float(np.median(jerk(xeK.reshape(N, R_EXEC, U)[..., :U - 1])))
        diff = xeK[lab == 1].mean(0) - xeK[lab == 0].mean(0)       # mu_B - mu_A, executed block, normalized units

        def run(X, k, targets):
            Xo = eng.integrate(X, k)
            E = eng.to_env(Xo[:, :R_EXEC])
            Do, go = disp(E, states[s])
            lo = modes(Do, go)
            xo = Xo[:, :R_EXEC, :U].reshape(len(X), -1)
            im = np.array([mahaK[t](x[None])[0] / mahaK[t].ref if mahaK[t] is not None else np.nan
                           for x, t in zip(xo, targets)])
            jr = jerk(xo.reshape(len(X), R_EXEC, U)[..., :U - 1]) / (jref + 1e-9)
            return lo == targets, im, jr

        res = {}
        nb = len(bases)
        for k in KS:
            X, T = [], []
            for bi in range(nb):
                sign = 1.0 if tgt[bi] == 1 else -1.0
                for c in CS:
                    x = xs[k, bi].copy()
                    x[:R_EXEC, :U] += (sign * c * diff).reshape(R_EXEC, U).astype(np.float32)
                    X.append(x)
                    T.append(tgt[bi])
            ok, im, jr = run(np.stack(X), k, np.array(T))
            res[f"C7_k{k}_success"] = ok.reshape(nb, len(CS))
            res[f"C7_k{k}_in_mode"] = im.reshape(nb, len(CS))
            res[f"C7_k{k}_jerk"] = jr.reshape(nb, len(CS))
        own = str(src / f"s{s:03d}.npz")
        others = [v for f, v in gdirs.items() if Path(f).name != Path(own).name or a.dir_split != a.split]
        if modes.kind == "gripper" and others:
            dg = np.mean([v / np.linalg.norm(v) for v in others], 0)
            dg /= np.linalg.norm(dg)
            # requested command: target mode's gripper sign
            gB = 1.0 if modes.gpos_is_B else -1.0
            X, T = [], []
            for bi in range(nb):
                want = gB if tgt[bi] == 1 else -gB
                for al in ALPHAS:
                    x = xs[0, bi].copy()
                    x[:R_EXEC, :U] += (want * al * dg).reshape(R_EXEC, U).astype(np.float32)
                    X.append(x)
                    T.append(tgt[bi])
            ok, im, jr = run(np.stack(X), 0, np.array(T))
            res.update(X0_success=ok.reshape(nb, len(ALPHAS)), X0_in_mode=im.reshape(nb, len(ALPHAS)),
                       X0_jerk=jr.reshape(nb, len(ALPHAS)), X0_n_dirs=len(others))
        np.savez_compressed(fo, cs=CS, alphas=ALPHAS, ks=np.array(KS), kind=modes.kind, **res)
        print(f"[rev] {a.model} s{s:03d} {modes.kind} C7@0 flip(c<=1)={res['C7_k0_success'][:, :4].any(1).mean():.2f}"
              + (f" xfer flip(a<=4)={res['X0_success'][:, :6].any(1).mean():.2f}" if "X0_success" in res else ""), flush=True)
    print(f"[rev] REVISE DONE {a.model} {a.split}", flush=True)


if __name__ == "__main__":
    main()
