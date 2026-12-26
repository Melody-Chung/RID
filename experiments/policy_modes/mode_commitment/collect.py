"""mode_commitment GPU collection, one resumable file per state: E1 (trajectory cache), E2 (flip susceptibility),
E3 (steering arms T / C1 / C2 / C3 / C5 / C6), E4 (practical CTMS with N0 = 32 discovery samples).

Usage: python -m experiments.policy_modes.mode_commitment.collect --model pi05_droid --split dev --out runs/policy_modes/mode_commitment/pi05_droid
Per state writes <out>/s<idx>.npz (+ .json meta). Existing files are skipped (crash-resume).
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from experiments.policy_modes.mode_commitment.common import (MODELS, R_EXEC, Displacer, Maha, Modes, jerk, load_states, logreg,
    make_splits, standardize_fit)

ALPHAS = np.array([0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16], np.float32)   # push size, in units of sigma_k (standardized norm)
ARMS = ("probe", "random", "meandiff")
N_FIT = 384                                                          # probe fit set; samples 384..511 are held out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=list(MODELS))
    p.add_argument("--split", default="dev")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--K", type=int, default=10)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--only-steer", type=int, default=0, help="stop after this many steer states (smoke)")
    p.add_argument("--e1-only", action="store_true")
    p.add_argument("--no-e3", action="store_true", help="E1 + E2 only (replication models)")
    p.add_argument("--n-pert", type=int, default=64)
    p.add_argument("--eps", default="0.1,0.25,0.5")
    p.add_argument("--ctrl-every", type=int, default=6)
    p.add_argument("--states", default="", help="explicit comma list of state indices")
    a = p.parse_args()
    config, ckpt, data, U = MODELS[a.model]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    splits = make_splits(Path(__file__).resolve().parents[3] / "results/policy_modes/mode_commitment/splits.json")
    idx = [int(s) for s in a.states.split(",")] if a.states else splits[data][a.split]
    if a.limit:
        idx = idx[:a.limit]
    states = load_states(data)
    disp = Displacer(data)
    from experiments.policy_modes.mode_commitment.engine import Engine
    eng = Engine(config, ckpt, batch=a.batch, K=a.K)
    H, D, K, N = eng.H, eng.D, a.K, a.n
    EPS = [float(e) for e in a.eps.split(",")]
    print(f"[mode_commitment] {a.model} split={a.split} states={len(idx)} H={H} D={D} K={K} N={N} batch={a.batch}", flush=True)
    t_all, n_steer, n_unimodal = time.monotonic(), 0, 0
    for si, s in enumerate(idx):
        f = out / f"s{s:03d}.npz"
        if f.exists() and (out / f"s{s:03d}.json").exists():
            m = json.load(open(out / f"s{s:03d}.json"))
            n_steer += m["steer"]
            continue
        t0 = time.monotonic()
        st = states[s]
        eng.set_obs(st["obs"])
        rng = np.random.default_rng(100_000 * K + s)
        Z = rng.standard_normal((N, H, D)).astype(np.float32)
        xs = eng.trajectories(Z)                                   # (K+1, N, H, D)
        xK = xs[-1]

        last = {}

        def label_of(X, modes):
            E = eng.to_env(X[:, :R_EXEC])
            Dd, g = disp(E, st)
            last.update(D=Dd, g=g, E=E)
            return modes(Dd, g), X[:, :R_EXEC, :U]

        E = eng.to_env(xK[:, :R_EXEC])
        Dd, g = disp(E, st)
        modes = Modes(Dd, g)
        lab = modes.labels
        xe = xs[:, :, :R_EXEC, :U].reshape(K + 1, N, -1)
        sig_full = xs.std(1)                                       # (K+1, H, D)
        res = dict(xe=xe.astype(np.float16), D=Dd.astype(np.float32), g=g.astype(np.int8), lab=lab.astype(np.int8),
                   env=E[:, :R_EXEC].astype(np.float16), sig_full_exec=sig_full[:, :R_EXEC, :U].astype(np.float32))
        meta = dict(state=s, episode=st["episode"], model=a.model, K=K, N=N, kind=modes.kind, p_B=modes.p_B, gap=modes.gap,
                    choice=modes.choice, rare=modes.rare, steer=False, ctrl=False)
        # sanity on every 20th state and the first: determinism, agreement with OpenPI's own sampler, to_env batching
        if si % 20 == 0:
            xs2 = eng.trajectories(Z[:a.batch])
            meta["det_max"] = float(np.abs(xs2 - xs[:, :a.batch]).max())
            ref = eng.reference_sample(Z[0])
            meta["ref_max"] = float(np.abs(ref[:, :U] - xK[0][:, :U]).max())
            meta["ref_max_all32"] = float(np.abs(ref - xK[0]).max())
            e1 = np.asarray(eng.policy._output_transform({"state": np.asarray(eng.inp["state"]),
                                                           "actions": xK[0][:R_EXEC]})["actions"])
            meta["to_env_max"] = float(np.abs(e1 - E[0]).max())
        steer = modes.choice or modes.rare
        ctrl = (not steer) and (n_unimodal % a.ctrl_every == 0)
        if not steer:
            n_unimodal += 1
        meta["steer"], meta["ctrl"] = bool(steer), bool(ctrl)
        if (steer or ctrl) and not a.e1_only:
            held = np.arange(N_FIT, N)
            # ---------------- E2 flip susceptibility
            nb = 3 if steer else 2
            bases2 = np.concatenate([held[lab[held] == c][:nb] for c in (0, 1)])
            eps_list = EPS if steer else [0.25]
            chi = np.full((len(eps_list), K, len(bases2)), np.nan, np.float32)
            chiD = np.zeros((len(eps_list), K, len(bases2), a.n_pert, 3), np.float16)
            chig = np.zeros((len(eps_list), K, len(bases2), a.n_pert), np.int8)
            for k in range(K):
                X, keys = [], []
                for ei, e in enumerate(eps_list):
                    for bi, b in enumerate(bases2):
                        X.append(xs[k, b][None] + e * sig_full[k][None] * rng.standard_normal((a.n_pert, H, D)).astype(np.float32))
                        keys.append((ei, bi))
                Xo = eng.integrate(np.concatenate(X), k)
                lo, _ = label_of(Xo, modes)
                lo = lo.reshape(len(keys), a.n_pert)
                chiD[:, k] = last["D"].reshape(len(eps_list), len(bases2), a.n_pert, 3)
                chig[:, k] = last["g"].reshape(len(eps_list), len(bases2), a.n_pert)
                for (ei, bi), l in zip(keys, lo):
                    chi[ei, k, bi] = (l != lab[bases2[bi]]).mean()
            res.update(chi=chi, chi_D=chiD, chi_g=chig, chi_eps=np.array(eps_list, np.float32), chi_bases=bases2, chi_base_lab=lab[bases2])
        if steer and not a.e1_only and not a.no_e3:
            held = np.arange(N_FIT, N)
            bases = np.concatenate([held[lab[held] == c][:8] for c in (0, 1)])
            src = lab[bases]
            tgt = 1 - src
            nb, na = len(bases), len(ALPHAS)
            mahaK = [Maha(xe[K][lab == c]) if (lab == c).sum() > 10 else None for c in (0, 1)]
            jref = float(np.median(jerk(xe[K].reshape(N, R_EXEC, U)[..., :U - 1])))
            S = dict(success=np.zeros((nb, 3, K, na), bool), maha_push=np.zeros((nb, 3, K, na), np.float32),
                     in_mode=np.full((nb, 3, K, na), np.nan, np.float32), jerk=np.zeros((nb, 3, K, na), np.float32),
                     typ_z=np.zeros((nb, 3, na), np.float32), cos_probe_md=np.zeros(K, np.float32),
                     probe_acc_held=np.zeros(K, np.float32), D_out=np.zeros((nb, 3, K, na, 3), np.float16),
                     g_out=np.zeros((nb, 3, K, na), np.int8),
                     env_probe=np.zeros((nb, K, na, R_EXEC, E.shape[-1]), np.float16))
            C6 = dict(success=np.zeros((nb, K, 16), bool), in_mode=np.full((nb, K, 16), np.nan, np.float32),
                      jerk=np.zeros((nb, K, 16), np.float32))
            E4 = dict(success=np.zeros((2, nb, K, na), bool), nB_disc=np.array([(lab[:32] == c).sum() for c in (0, 1)]))

            def out_metrics(xo_exec, targets):
                im = np.array([mahaK[t](x.reshape(1, -1))[0] / mahaK[t].ref if mahaK[t] is not None else np.nan
                               for x, t in zip(xo_exec.reshape(len(targets), -1), targets)])
                jr = jerk(xo_exec[..., :U - 1]) / (jref + 1e-9)
                return im, jr

            rdir = rng.standard_normal((nb, xe.shape[-1]))
            rdir /= np.linalg.norm(rdir, axis=1, keepdims=True)
            for k in range(K):
                Xf = xe[k, :N_FIT].astype(np.float64)
                mu, sd = standardize_fit(Xf)
                Xs = (Xf - mu) / sd
                w, b0 = logreg(Xs, lab[:N_FIT].astype(float))
                S["probe_acc_held"][k] = float(((((xe[k, held] - mu) / sd) @ w + b0 > 0) == lab[held]).mean())
                wp = w / (np.linalg.norm(w) + 1e-12)
                md = Xs[lab[:N_FIT] == 1].mean(0) - Xs[lab[:N_FIT] == 0].mean(0)
                md /= np.linalg.norm(md) + 1e-12
                S["cos_probe_md"][k] = float(wp @ md)
                mk = Maha(xe[k].astype(np.float64))
                X, keys = [], []
                for bi, bb in enumerate(bases):
                    sign = 1.0 if tgt[bi] == 1 else -1.0
                    for ai, dirv in enumerate((wp * sign, rdir[bi], md * sign)):
                        for li, al in enumerate(ALPHAS):
                            x = xs[k, bb].copy()
                            dx = (al * sd * dirv).reshape(R_EXEC, U)
                            x[:R_EXEC, :U] += dx
                            X.append(x)
                            keys.append((bi, ai, li))
                X = np.stack(X)
                pe = X[:, :R_EXEC, :U].reshape(len(X), -1)
                mp = mk(pe) / mk.ref
                Xo = eng.integrate(X, k)
                lo, xo = label_of(Xo, modes)
                Dk, gk, Ek = last["D"], last["g"], last["E"]
                tg = np.array([tgt[bi] for bi, _, _ in keys])
                im, jr = out_metrics(xo, tg)
                for j, (bi, ai, li) in enumerate(keys):
                    S["success"][bi, ai, k, li] = lo[j] == tgt[bi]
                    S["maha_push"][bi, ai, k, li] = mp[j]
                    S["in_mode"][bi, ai, k, li] = im[j]
                    S["jerk"][bi, ai, k, li] = jr[j]
                    S["D_out"][bi, ai, k, li] = Dk[j]
                    S["g_out"][bi, ai, k, li] = gk[j]
                    if ai == 0:
                        S["env_probe"][bi, k, li] = Ek[j]
                    if k == 0:
                        S["typ_z"][bi, ai, li] = float((X[j, :R_EXEC, :U] ** 2).mean())
                # ---- C6 renoise + reject (SDEdit from the base's own final chunk at level t_k), k >= 1
                if k >= 1:
                    tk = 1.0 - k / K
                    X = np.concatenate([tk * rng.standard_normal((16, H, D)).astype(np.float32) + (1 - tk) * xK[bb][None]
                                        for bb in bases])
                    Xo = eng.integrate(X, k)
                    lo, xo = label_of(Xo, modes)
                    tg = np.repeat(tgt, 16)
                    im, jr = out_metrics(xo, tg)
                    C6["success"][:, k] = (lo == tg).reshape(nb, 16)
                    C6["in_mode"][:, k] = im.reshape(nb, 16)
                    C6["jerk"][:, k] = jr.reshape(nb, 16)
                # ---- E4 practical CTMS: mean-difference direction from the first 32 samples only
                ld = lab[:32]
                if min(ld.sum(), 32 - ld.sum()) >= 2:
                    Xd = xe[k, :32].astype(np.float64)
                    mu32, sd32 = standardize_fit(Xd)
                    md32 = ((Xd[ld == 1] - mu32) / sd32).mean(0) - ((Xd[ld == 0] - mu32) / sd32).mean(0)
                    md32 /= np.linalg.norm(md32) + 1e-12
                    X = []
                    for bi, bb in enumerate(bases):
                        sign = 1.0 if tgt[bi] == 1 else -1.0
                        for al in ALPHAS:
                            x = xs[k, bb].copy()
                            x[:R_EXEC, :U] += (sign * al * sd32 * md32).reshape(R_EXEC, U)
                            X.append(x)
                    lo, _ = label_of(eng.integrate(np.stack(X), k), modes)
                    E4["success"][0, :, k] = (lo.reshape(nb, na) == tgt[:, None])
            # ---- C5 action residual in the normalized action space
            muF = np.stack([xK[lab == c].mean(0) for c in (0, 1)])
            Xr = xK[bases] + muF[tgt] - muF[src]
            lo, xo = label_of(Xr, modes)
            im, jr = out_metrics(xo, tgt)
            res.update({f"S_{k}": v for k, v in S.items()})
            res.update({f"C6_{k}": v for k, v in C6.items()})
            res.update({f"E4_{k}": v for k, v in E4.items()})
            res.update(C5_success=lo == tgt, C5_in_mode=im, C5_jerk=jr, bases=bases, src=src, alphas=ALPHAS)
            n_steer += 1
        np.savez_compressed(f, **res)
        meta["elapsed_s"] = time.monotonic() - t0
        json.dump(meta, open(out / f"s{s:03d}.json", "w"))
        print(f"[mode_commitment] {a.model} {si + 1}/{len(idx)} s{s:03d} {meta['kind']} pB={meta['p_B']:.2f} gap={meta['gap']:.1f}cm "
              f"choice={meta['choice']} rare={meta['rare']} ctrl={meta['ctrl']} {meta['elapsed_s']:.0f}s "
              f"(total {time.monotonic() - t_all:.0f}s)" + (f" det={meta['det_max']:.2g} ref={meta['ref_max']:.2g} "
                                                            f"env={meta['to_env_max']:.2g}" if "det_max" in meta else ""),
              flush=True)
        if a.only_steer and n_steer >= a.only_steer:
            break
    print(f"[mode_commitment] COLLECT DONE {a.model} {a.split} {time.monotonic() - t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
