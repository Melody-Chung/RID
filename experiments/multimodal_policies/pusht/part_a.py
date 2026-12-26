"""pusht part A for one policy: G1 (task), G2 (sides), B1's noise metrics, probe, re-sampling.

    python -m experiments.multimodal_policies.pusht.part_a --model runs/multimodal_policies/pusht/models/flow_both_s0.pt --out runs/multimodal_policies/pusht/part_a
"""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.policy_modes.noise_diversity.analyze import ratio_pc1
from experiments.multimodal_policies.pusht.data import obs_of
from experiments.multimodal_policies.pusht.policy import Policy
from experiments.multimodal_policies.pusht.rollout import chunk_turn, noise, run
from experiments.multimodal_policies.pusht.sim import Pool
from experiments.policy_modes.mode_commitment.common import cv_auc


def beyond_gauss(E, rng, n_null=300):
    """E (K, 2) end points: two-cluster gap ratio against Gaussians of the same covariance and K."""
    r = ratio_pc1(E)
    C = np.cov(E.T) + 1e-9 * np.eye(2)
    null = [ratio_pc1(rng.multivariate_normal([0, 0], C, len(E))) for _ in range(n_null)]
    return r, float(np.percentile(null, 99))


def open_loop(pol, prev, cur, K, rng, jac=True):
    """Per state: variance, Jacobian closure and R2, two clusters. Actions relative to the pusher, px, first 8 rows."""
    Z = noise(np.arange(K) + 5000, 0)[:, 0]
    rows, acts = [], []
    if jac and pol.kind == "flow":
        O = obs_of(prev, cur)
        J0, J1 = (pol.jacobians(O, np.repeat(Z[k][None], len(O), 0)) for k in (0, 1))
    for n, (p, c) in enumerate(zip(prev, cur)):
        o = obs_of(p, c)
        X = pol(np.repeat(o[None], K, 0), Z)[:, :8] - c[:2]
        acts.append(X[:64])
        F = X.reshape(K, -1)
        r, q = beyond_gauss(X[:64, -1], rng)
        sd = float(np.linalg.svd(X[:, -1] - X[:, -1].mean(0), compute_uv=False)[0] / np.sqrt(K - 1))
        row = dict(ratio=r, null99=q, two=bool(r > q), end_sd=sd, move=float(np.linalg.norm(X[:, -1].mean(0))))
        if jac and pol.kind == "flow":
            J = J0[n].reshape(32, -1) * 256
            dF = F - F.mean(0)
            pred = (Z - Z.mean(0)).reshape(K, -1) @ J
            row.update(closure=float((J ** 2).sum() / F.var(0, ddof=1).sum()), r2=float(1 - ((dF - pred) ** 2).sum() / (dF ** 2).sum()))
            J2 = J1[n].reshape(32, -1) * 256
            row["jcos"] = float((J * J2).sum() / np.linalg.norm(J) / np.linalg.norm(J2))
            sv = np.linalg.svd(J, compute_uv=False) ** 2
            row["n90"] = int(np.searchsorted(np.cumsum(sv) / sv.sum(), 0.9) + 1)
        rows.append(row)
    return rows, np.array(acts)


def share(A):
    """A (states, K, 8, 2): E_o Var_z / Var, per coordinate, summed over rows."""
    w = A.var(1, ddof=1).mean(0)
    t = w + A.mean(1).var(0, ddof=1)
    return (w.sum(0) / t.sum(0)).tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", default="runs/multimodal_policies/pusht/data")
    p.add_argument("--out", default="runs/multimodal_policies/pusht/part_a")
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pol = Policy(a.model)
    S = dict(np.load(Path(a.data) / "states.npz"))
    if a.limit:
        S = {k: v[:a.limit] for k, v in S.items()}
    rng, pool, res = np.random.default_rng(0), Pool(), dict(name=pol.name)
    K = 64 if pol.kind == "flow" else 1

    o = obs_of(S["sym"][:1], S["sym"][:1])
    z = noise([1], 0)[:, 0]
    res["det"] = float(np.abs(pol(o, z) - pol(o, z)).max())
    g = run(pool, pol, S["rand"], np.arange(len(S["rand"])) + 100)
    res["g1"] = dict(mean_best=float(g["best"].mean()), success95=float((g["best"] > 0.95).mean()), ge80=float((g["best"] >= 0.8).mean()))

    res["sides"], arrays = {}, {}
    for key in ("sym", "calib", "shift5", "shift10", "shift20", "shift40"):
        st = S[key]
        r = run(pool, pol, np.repeat(st, K, 0), np.tile(np.arange(K) + 1000, len(st)), steps=40)
        side, turn = r["side"].reshape(-1, K), r["turn"].reshape(-1, K)
        first = chunk_turn(r["start"], r["first"]).reshape(-1, K)
        P, N = (side == 1).mean(1), (side == -1).mean(1)
        sw = (np.abs(first) >= 10) & (side != 0)
        res["sides"][key] = dict(pos=P.tolist(), neg=N.tolist(), none=float((side == 0).mean()),
                                 minority_median=float(np.median(np.minimum(P, N))), states_min25=float((np.minimum(P, N) >= .25).mean()),
                                 pooled_neg=float(N.mean()), pooled_pos=float(P.mean()),
                                 switch=float((np.sign(first[sw]) != side[sw]).mean()) if sw.any() else None, n_switch=int(sw.sum()))
        arrays[f"turn_{key}"], arrays[f"first_{key}"] = turn, first
        if key == "sym":
            arrays["paths"] = r["states"].reshape(len(st), K, -1, 5)[:8].astype(np.float32)
            arrays["contact"] = r["contact"].reshape(-1, K)[:8]
    if pol.kind == "flow":
        for key, pv, cu in (("sym", S["sym"], S["sym"]), ("ordinary", S["ord_prev"], S["ord_cur"])):
            rows, A = open_loop(pol, pv, cu, 512 if key == "sym" else 64, rng)
            res[key] = dict(share=share(A), rows=rows)
        # probe: side of the predicted first chunk from its noise
        Z = noise(np.arange(512) + 5000, 0)[:, 0]
        auc, dirs = [], []
        for s in S["sym"]:
            X = pol(np.repeat(obs_of(s, s)[None], 512, 0), Z)
            t = chunk_turn(np.repeat(s[None], 512, 0), X)
            y = (t > 0).astype(int)
            if min(y.mean(), 1 - y.mean()) >= 0.05:
                auc.append(cv_auc(Z.reshape(512, -1), y))
                d = Z.reshape(512, -1)[y == 1].mean(0) - Z.reshape(512, -1)[y == 0].mean(0)
                dirs.append(d / np.linalg.norm(d))
        res["probe"] = dict(states=len(auc), auc_median=float(np.median(auc)) if auc else None)
        if len(dirs) > 1:
            C = np.array(dirs) @ np.array(dirs).T
            res["probe"]["direction_cos_between_states"] = float(np.median(C[np.triu_indices(len(dirs), 1)]))
            arrays["dirs"] = np.array(dirs)
    pool.close()
    np.savez_compressed(out / f"{pol.name}.npz", **arrays)
    (out / f"{pol.name}.json").write_text(json.dumps(res))
    s = res["sides"]["sym"]
    print(f"[pusht] {pol.name}: det {res['det']:.2g} G1 best coverage {res['g1']['mean_best']:.3f}; symmetric: pos {s['pooled_pos']:.2f} "
          f"neg {s['pooled_neg']:.2f} none {s['none']:.2f}, states with rarer side >= 25 % {s['states_min25']:.2f}, switch {s['switch']}; "
          + (f"share ord {np.round(res['ordinary']['share'], 2)} sym {np.round(res['sym']['share'], 2)} two-cluster sym "
             f"{np.mean([r['two'] for r in res['sym']['rows']]):.2f} ord {np.mean([r['two'] for r in res['ordinary']['rows']]):.2f} "
             f"probe {res['probe']}" if pol.kind == "flow" else ""), flush=True)


if __name__ == "__main__":
    main()
