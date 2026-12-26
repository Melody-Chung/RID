"""decision_points (GPU, pi0-LIBERO, offline on the jacobian states): at decision points, steer from one of pi0's modes toward
the other with a noise nudge (our map / the state's Jacobian / a random push) or an action residual, and check whether
the result switches mode while staying one of pi0's own actions. See DESIGN.md.

    python -m experiments.gripper_commands.decision_points.collect --checkpoint .local/models/pi0-libero --out runs/gripper_commands/decision_points/full
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np

from rid.pi0_libero import Pi0LiberoBackend
from rid.mapper import NoiseMapper, Segment, calibrate
from experiments.policy_modes.primitives.analyze import disp
from experiments.noise_action_map.jacobian.trigger import features, two_means

H_EXEC, DIMS, R_IN, JAC_H = 8, 7, 10, 0.5
ALPHAS = (0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0)
N_FRESH = 16
NOISE_ARMS = ("noise_map", "noise_jac", "noise_rand")


def load_states(root):
    """jacobian states in the order of primitives.analyze.load, with the saved observation."""
    out = []
    for tdir in sorted(Path(root).glob("*_*")):
        if not (tdir / "states.jsonl").exists():
            continue
        by_ep = defaultdict(list)
        for line in open(tdir / "states.jsonl"):
            s = json.loads(line)
            by_ep[(s["driver"], s["seed"])].append(s)
        for (driver, seed), sts in by_ep.items():
            f = tdir / f"{driver}_ep{seed}.npz"
            if not f.exists():
                continue
            a = np.load(f)
            for i, s in enumerate(sts[:len(a["z"])]):
                out.append(dict(s=s, z=a["z"][i].astype(np.float32), acts=a["actions"][i], front=a["front"][i],
                                wrist=a["wrist"][i], state=a["state"][i]))
    return out


def cluster_space(mapper, A):
    """(K, H, 7) env actions -> clustering space [8-step displacement cm, 3 * gripper sign] (jacobian trigger)."""
    D = np.stack([disp(mapper, a, H_EXEC) for a in A])
    G = np.sign(A[:, :H_EXEC, 6].mean(1))
    return np.concatenate([D, 3.0 * G[:, None]], 1)


def typ(z):
    return float((z[:, :DIMS] ** 2).mean())


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--collect", default="runs/noise_action_map/jacobian/collect")
    p.add_argument("--probe", default="rid/assets/pi0_libero_mapper.json")
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--limit", type=int, default=0)
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "raw.npz").exists():
        raise SystemExit(f"{out}/raw.npz exists; use a new --out")
    be = Pi0LiberoBackend(a.checkpoint, a.batch)
    calib = calibrate(a.probe)
    mapper = NoiseMapper(calib, be.H, be.internal_dim)
    states = load_states(a.collect)
    cand = [i for i, st in enumerate(states) if features(mapper, st["acts"])[0]["choice"]]
    if a.limit:
        cand = cand[:a.limit]
    print(f"[decision_points] {len(states)} states, {len(cand)} decision points (saved samples)", flush=True)
    rng = np.random.default_rng(0)
    rec = defaultdict(list)
    per_state = defaultdict(list)
    checks = dict(redecode_err=[], alpha0_err=[])
    t0 = time.monotonic()
    for n_done, i in enumerate(cand):
        st = states[i]
        s = st["s"]
        ctx = be.context({"observation/image": st["front"], "observation/wrist_image": st["wrist"],
                          "observation/state": st["state"], "prompt": s["language"]})
        Z = st["z"]
        X = be.denoise(ctx, Z)
        A = np.clip(np.stack([be.to_env(x, ctx.state) for x in X]), -1, 1)
        checks["redecode_err"].append(float(np.abs(A[:, :H_EXEC] - np.clip(st["acts"][:, :H_EXEC], -1, 1)).max()))
        if n_done == 0:
            checks["determinism"] = float(np.abs(be.denoise(ctx, Z[:a.batch]) - X[:a.batch]).max())
        f, _ = features(mapper, A)
        C = cluster_space(mapper, A)
        lab, cen = two_means(C)
        G = np.sign(A[:, :H_EXEC, 6].mean(1))
        gdiff = len({np.sign(G[lab == k].mean()) for k in (0, 1) if (lab == k).any()}) > 1
        kind = "gripper" if gdiff else "motion"
        # on-manifold reference: nearest-sample distance / median pair distance
        flat = A[:, :H_EXEC, :DIMS].reshape(len(A), -1)
        pd = np.linalg.norm(flat[:, None] - flat[None], axis=-1)
        med_pair = float(np.median(pd[np.triu_indices(len(A), 1)]))
        loo = np.where(np.eye(len(A), dtype=bool), np.inf, pd).min(1) / med_pair
        thr = float(np.percentile(loo, 95))
        near = lambda act: float(np.linalg.norm(flat - act[:H_EXEC, :DIMS].ravel(), axis=1).min() / med_pair)
        per_state["idx"].append(i)
        per_state["task"].append(s["task"])
        per_state["driver"].append(s["driver"])
        per_state["kind"].append(kind)
        per_state["choice_redecoded"].append(bool(f["choice"]))
        per_state["thr"].append(thr)
        per_state["gap"].append(float(np.linalg.norm(cen[0, :3] - cen[1, :3])))
        per_state["minority"].append(float(min(lab.mean(), 1 - lab.mean())))
        if not f["choice"] or lab.min() == lab.max():
            print(f"[decision_points] state {i}: no longer a decision point after re-decoding; skipped", flush=True)
            continue
        # fresh samples for best-of-16
        Zf = rng.standard_normal((N_FRESH, be.H, be.internal_dim)).astype(np.float32)
        Af = np.clip(np.stack([be.to_env(x, ctx.state) for x in be.denoise(ctx, Zf)]), -1, 1)
        Cf = cluster_space(mapper, Af)
        for src in (0, 1):
            tgt = 1 - src
            idx = np.flatnonzero(lab == src)
            m = int(idx[np.argmin(np.linalg.norm(C[idx] - cen[src], axis=1))])
            z0, x0, a0, c0 = Z[m], X[m], A[m], C[m]
            gap = cen[tgt] - c0
            g0, gB = a0[:H_EXEC, 6].mean(), A[lab == tgt, :H_EXEC, 6].mean()
            u = np.zeros(6)
            for d in range(3):
                ups = calib["axes"][("+" if gap[d] >= 0 else "-") + "xyz"[d]]["unit_per_step"]
                u[d] = gap[d] / (H_EXEC * ups)
            grip_flip = np.sign(gB) != np.sign(g0)

            def residual(alpha):
                r = a0.copy()
                r[:H_EXEC, :3] += alpha * u[:3]
                r[:H_EXEC, 6] += alpha * (gB - g0)
                return np.clip(r, -1, 1)

            def dz_map(alpha):
                dz = mapper.delta(Segment("", H_EXEC), alpha * u)
                if grip_flip:
                    dz[:, 6] = alpha * np.sign(gB) * calib["grip_noise"]
                return dz

            # the state's own Jacobian at the medoid (noise rows 0-9, dims 0-6 -> internal rows 0-7, dims 0-6)
            P = []
            for r in range(R_IN):
                for d in range(DIMS):
                    z = z0.copy()
                    z[r, d] += JAC_H
                    P.append(z)
            XP = be.denoise(ctx, np.stack(P))
            M = ((XP[:, :H_EXEC, :DIMS] - x0[None, :H_EXEC, :DIMS]) / JAC_H).reshape(len(P), -1).T   # (56, 70)
            want = (be.to_internal(residual(1.0), ctx.state) - be.to_internal(a0, ctx.state))[:H_EXEC, :DIMS].ravel()
            lam = 1e-2 * np.linalg.norm(M, 2) ** 2
            dz_j = np.zeros_like(z0)
            dz_j[:R_IN, :DIMS] = (M.T @ np.linalg.solve(M @ M.T + lam * np.eye(len(M)), want)).reshape(R_IN, DIMS)
            rdir = rng.standard_normal(z0.shape).astype(np.float32) * (dz_map(1.0) != 0)
            Zs, tags = [], []
            for alpha in ALPHAS:
                dm = dz_map(alpha)
                Zs += [z0 + dm, z0 + alpha * dz_j, z0 + rdir * np.linalg.norm(dm) / (np.linalg.norm(rdir) + 1e-9)]
                tags += [(arm, alpha) for arm in NOISE_ARMS]
            Zs.append(z0)                                      # alpha = 0 check
            Xs = be.denoise(ctx, np.stack(Zs))
            As = np.clip(np.stack([be.to_env(x, ctx.state) for x in Xs]), -1, 1)
            checks["alpha0_err"].append(float(np.abs(As[-1, :H_EXEC] - a0[:H_EXEC]).max()))
            results = [(arm, al, As[k], typ(Zs[k])) for k, (arm, al) in enumerate(tags)]
            results += [("residual", al, residual(al), typ(z0)) for al in ALPHAS]
            j = int(np.argmin(np.linalg.norm(Cf - cen[tgt], axis=1)))
            results.append(("best_of_16", 1.0, Af[j], typ(Zf[j])))
            Cr = cluster_space(mapper, np.stack([r[2] for r in results]))
            for k, (arm, al, act, ty) in enumerate(results):
                rec["state"].append(i)
                rec["src"].append(src)
                rec["kind"].append(kind)
                rec["arm"].append(arm)
                rec["alpha"].append(al)
                rec["reached"].append(bool(np.linalg.norm(Cr[k] - cen[tgt]) < np.linalg.norm(Cr[k] - cen[src])))
                rec["t"].append(float((Cr[k] - c0) @ gap / (gap @ gap + 1e-9)))
                rec["near"].append(near(act))
                rec["thr"].append(thr)
                rec["dA"].append(float(np.linalg.norm(act[:H_EXEC, :DIMS] - a0[:H_EXEC, :DIMS])))
                rec["typ"].append(ty)
                rec["grip_flip"].append(bool(grip_flip))
            rec_any = float(np.mean([np.linalg.norm(c - cen[tgt]) < np.linalg.norm(c - cen[src]) for c in Cf]))
            per_state["fresh_in_target"].append(rec_any)
        el = time.monotonic() - t0
        print(f"[decision_points] {n_done + 1}/{len(cand)} state {i} task {s['task']} {kind} gap={per_state['gap'][-1]:.1f}cm "
              f"thr={thr:.2f} redecode={checks['redecode_err'][-1]:.4f} {el:.0f}s", flush=True)
    checks = {k: (float(np.max(v)) if isinstance(v, list) and v else v) for k, v in checks.items()}
    arrays = {f"r_{k}": np.asarray(v) for k, v in rec.items()}
    arrays.update({f"s_{k}": np.asarray(v) for k, v in per_state.items()})
    info = dict(alphas=ALPHAS, n_states=len(states), n_candidates=len(cand), checks=checks, jac_h=JAC_H,
                n_fresh=N_FRESH, probe=a.probe)
    np.savez_compressed(out / "raw.npz", info_json=json.dumps(info), **arrays)
    print(f"[decision_points] checks {checks}")
    print(f"===== decision_points collect wrote {out}", flush=True)


if __name__ == "__main__":
    main()
