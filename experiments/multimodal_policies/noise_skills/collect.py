"""noise_skills: build the noise skills (B4 statistics, then refinement), set the residuals, test all arms. See DESIGN.md.

    python -m experiments.multimodal_policies.noise_skills.collect --name flow_s0_k2
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from experiments.multimodal_policies.avoiding.policy import Policy, noise
from experiments.multimodal_policies.avoiding.rollout import EXEC
from experiments.multimodal_policies.avoiding.sim import GAP_X, LEVEL_Y, Pool
from experiments.multimodal_policies.noise_skills.rollout import COUNT, run

SK = [(L, S) for L in range(3) for S in (-1, 1)]
HOLD, ONCE, PUSH = (0.15, 0.3, 0.6, 0.9, 1.25, 1.75, 2.5), (0.3, 0.6, 1.25, 2.0, 2.75, 3.5), (1.0, 2.0, 3.0)
ARMS = ("alone", "fresh", "skill_b4", "skill", "skill_all", "skill_once", "push", "random", "res_hold", "res_once", "res_match", "ctrl")
CAP, FLOOR = 1.25, 0.4


def capped(mu, sd):
    m, v = (mu ** 2).mean(), (sd ** 2).mean()
    return mu * min(1.0, np.sqrt(max(CAP - v, 0.0) / m)) if m > 0 else mu


def b4_skills(f):
    z, out = np.load(f), {}
    for L, S in SK:
        sel = []
        for s in np.flatnonzero(z["st_L"] == L):
            i = np.flatnonzero((z["sid"] == s) & (z["mode"] == 1) & z["valid"] & np.isfinite(z["xcross"]))
            g = z["gaps"][i, L]
            ref = 0.5 if L == 0 else np.bincount(g).argmax()
            sel += list(z["k"][i[(np.sign(g - ref) == S) & z["success"][i]]])
        Z = z["Z"][np.array(sel, int)] if sel else np.zeros((0, 32))
        n, k = len(Z), 8.0
        mu = Z.sum(0) / (n + k)
        sd = np.sqrt((((Z - Z.mean(0)) ** 2).sum(0) + k) / (n + k)) if n else np.ones(32)
        out[L, S] = dict(mu=capped(mu, sd), sd=sd, n=n)
    return out


def b4_direction(f):
    """Mean unit cov(noise, crossing x) over B4's states, `held`."""
    z, B = np.load(f), []
    F = z["Z"] - z["Z"].mean(0)
    for s in range(len(z["st_L"])):
        i = np.flatnonzero((z["sid"] == s) & (z["mode"] == 1) & z["valid"] & np.isfinite(z["xcross"]))
        x = z["xcross"][i]
        b = F[z["k"][i]].T @ (x - x.mean())
        B.append(b / (np.linalg.norm(b) + 1e-12))
    b = np.mean(B, 0)
    return b / np.linalg.norm(b)


def commands(pool, pol, streams, per_cell, cells):
    """Decision points with a reference episode. cells "row": per_cell commands per row; "skill": per_cell per (row, direction)."""
    base = run(pool, pol, [dict(inc=[], later=int(s)) for s in streams])
    P = []
    for s, b in zip(streams, base):
        if not b["success"]:
            continue
        for L in range(3):
            t = 0 if L == 0 else int(np.argmax(b["path"][:, 1] >= LEVEL_Y[L - 1]))
            P.append(dict(stream=int(s), L=L, inc=np.diff(b["des"][: t + 1].astype(np.float64), axis=0).tolist(), later=500000 + int(s)))
    R, out = run(pool, pol, P), {}
    for p, r in zip(P, R):
        if not r["success"]:
            continue
        L, g = p["L"], r["gaps"][p["L"]]
        n = len(GAP_X[L])
        for S in ((1 if (p["stream"] + L) % 2 == 0 else -1),) if 0 < g < n - 1 else ((1,) if g == 0 else (-1,)):
            c = dict(p, S=S, own=g, gap=g + S, xt=GAP_X[L][g + S], ref=r)
            out.setdefault((L, S) if cells == "skill" else L, []).append(c)
    return {k: v[:per_cell] for k, v in out.items()}, float(np.mean([b["success"] for b in base]))


ep = lambda c, arm, /, **k: dict(inc=c["inc"], L=c["L"], later=c["later"], arm=arm, **k)
good = lambda r, c: bool(r["success"] and r["gaps"][c["L"]] == c["gap"])


def cost(r, c):
    d = 100 * abs(r["xcross"] - c["xt"]) if np.isfinite(r["xcross"]) else 15.0
    return min(d, 15.0) + (15.0 if not r["success"] else 0.0)


def refine(pool, pol, lib, cal, rounds, M, per, keep, seed):
    rng, log, elite = np.random.default_rng([seed, 77]), [], {}
    lib = {k: dict(v) for k, v in lib.items()}
    for q in range(rounds):
        eps, key = [], []
        for k in SK:
            for m in range(M):
                z = lib[k]["mu"] + lib[k]["sd"] * rng.standard_normal(32)
                for j in range(per):
                    c = cal[k][(m * per + j) % len(cal[k])]
                    eps.append(ep(c, "skill", z=z))
                    key.append((k, m, c, z))
        R = run(pool, pol, eps)
        row = {}
        for k in SK:
            J, G, ZZ = np.zeros(M), [], np.zeros((M, 32))
            for r, (kk, m, c, z) in zip(R, key):
                if kk == k:
                    J[m] += cost(r, c) / per
                    ZZ[m] = z
                    G.append(good(r, c))
            E = ZZ[np.argsort(J, kind="stable")[:keep]]
            elite[k] = E
            mu = 0.3 * lib[k]["mu"] + 0.7 * E.mean(0)
            sd = np.maximum(0.3 * lib[k]["sd"] + 0.7 * E.std(0, ddof=1), FLOOR)
            row[f"{k[0]}|{k[1]}"] = dict(success=float(np.mean(G)), cost=float(J.mean()))
            lib[k] = dict(mu=capped(mu, sd), sd=sd)
        log.append(row)
        print(f"[noise_skills] refine round {q + 1}: " + " ".join(f"row{k[0] + 1}{'+' if k[1] > 0 else '-'} {row[f'{k[0]}|{k[1]}']['success']:.2f}" for k in SK), flush=True)
    return lib, elite, log


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--models", default="runs/multimodal_policies/avoiding/models")
    p.add_argument("--b4", default="runs/multimodal_policies/noise_skills/map/data")
    p.add_argument("--out", default="runs/multimodal_policies/noise_skills/skills/data")
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--streams", type=int, default=64)
    p.add_argument("--cal", type=int, default=12)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--m", type=int, default=40)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / f"{a.name}.json").exists():
        raise SystemExit(f"{out}/{a.name}.json exists; use a new --out")
    t0, seed = time.monotonic(), int(a.name.split("_s")[1][0])
    per, keep = 4, max(2, a.m // 4)
    COUNT.update(name=a.name, t0=t0, total=int(2 * a.streams * 3.75 + a.rounds * a.m * per * 6 + (len(HOLD) + len(ONCE) + len(PUSH)) * 6 * a.cal + (len(ARMS) + 1) * 3 * a.episodes))
    pol, pool = Policy(Path(a.models) / f"{a.name}.pt"), Pool(a.workers)
    test, base_ok = commands(pool, pol, 1000 + np.arange(a.streams), a.episodes, "row")
    cal, _ = commands(pool, pol, 3000 + np.arange(a.streams), a.cal, "skill")
    if set(cal) != set(SK):
        raise SystemExit(f"calibration states missing: {set(SK) - set(cal)}")
    L0 = b4_skills(Path(a.b4) / f"{a.name}.npz")
    w = b4_direction(Path(a.b4) / f"{a.name}.npz")
    lib, elite, log = refine(pool, pol, L0, cal, a.rounds, a.m, per, keep, seed)
    LA = {}
    for S in (-1, 1):
        E = np.concatenate([elite[L, S] for L in range(3)])
        sd = np.maximum(E.std(0, ddof=1), FLOOR)
        LA[S] = dict(mu=capped(E.mean(0), sd), sd=sd)
    # ---- fixed settings of the residuals and of the push
    G = [("res_hold", v) for v in HOLD] + [("res_once", v) for v in ONCE] + [("push", v) for v in PUSH]
    make = lambda c, k, v: ep(c, k, push=w, c=c["S"] * v) if k == "push" else ep(c, k, dx=c["S"] * v / 100, protocol="once" if k == "res_once" else "hold")
    eps = [(k, v, sk, c) for k, v in G for sk in SK for c in cal[sk]]
    R, tab = run(pool, pol, [make(c, k, v) for k, v, _, c in eps]), {}
    for r, (k, v, sk, c) in zip(R, eps):
        tab.setdefault((k, sk), {}).setdefault(v, []).append(good(r, c))
    best = {q: max(t, key=lambda v: (np.mean(t[v]), -v)) for q, t in tab.items()}
    match = {}
    for sk in SK:                                                # mean first-chunk displacement of the skill against the policy's own noise
        C, E = cal[sk], np.random.default_rng([seed, 5]).standard_normal((64, 32))
        st = np.array([c["ref"]["s0"] for c in C])
        zs, zo = lib[sk]["mu"] + lib[sk]["sd"] * E, E
        f = lambda z: pol(np.repeat(st[:, :2], 64, 0), np.repeat(st[:, 2:], 64, 0), np.tile(z.reshape(64, 16, 2), (len(C), 1, 1)))[:, :EXEC, 0].sum(1).mean()
        match[sk] = float(max(0.0, sk[1] * (f(zs) - f(zo))) / EXEC)
    print(f"[noise_skills] {a.name} settings " + json.dumps({f"{k}|row{s[0] + 1}{'+' if s[1] > 0 else '-'}": v for (k, s), v in best.items()}) + f" {time.monotonic() - t0:.0f}s", flush=True)
    # ---- test
    eps, key = [], []
    for L in range(3):
        for c in test[L]:
            k = (L, c["S"])
            e = np.random.default_rng([seed, c["stream"], L, 11]).standard_normal(32)
            u = np.random.default_rng([seed, c["stream"], L, 12]).standard_normal(32)
            s = lib[k]
            z = s["mu"] + s["sd"] * e
            q = dict(alone=ep(c, "alone"), fresh=ep(c, "fresh", z=e), skill_b4=ep(c, "skill", z=L0[k]["mu"] + L0[k]["sd"] * e), skill=ep(c, "skill", z=z),
                     skill_all=ep(c, "skill", z=LA[c["S"]]["mu"] + LA[c["S"]]["sd"] * e), skill_once=ep(c, "skill", z=z, protocol="once"),
                     push=make(c, "push", best["push", k]), random=ep(c, "skill", z=np.linalg.norm(s["mu"]) * u / np.linalg.norm(u) + s["sd"] * e),
                     res_hold=make(c, "res_hold", best["res_hold", k]), res_once=make(c, "res_once", best["res_once", k]),
                     res_match=ep(c, "res", dx=c["S"] * match[k]), ctrl=ep(c, "ctrl", xt=c["xt"], u=0.0125))
            for n in ARMS:
                eps.append(q[n])
                key.append((n, c))
    R = run(pool, pol, eps)
    pool.close()
    Z = noise(np.arange(256) + 20000, 0)[:, 0]
    cloud, rows = {}, {n: [] for n in ARMS}
    for r, (n, c) in zip(R, key):
        if n == "alone":
            X = 100 * pol(np.repeat(r["s0"][None, :2], 256, 0), np.repeat(r["s0"][None, 2:], 256, 0), Z)[:, :EXEC].reshape(256, -1)
            D = np.linalg.norm(X[:, None] - X[None], axis=-1)
            np.fill_diagonal(D, np.inf)
            cloud[c["L"], c["stream"]] = (X, float(np.median(D.min(1))))
    for r, (n, c) in zip(R, key):
        X, own = cloud[c["L"], c["stream"]]
        P, i = r["path"][r["t0"]: r["t0"] + 12].astype(float), c["L"]
        rows[n].append(dict(stream=c["stream"], L=i, S=c["S"], own=c["own"], want=c["gap"], gap=r["gaps"][i], good=good(r, c), success=r["success"], collided=r["collided"],
                            moved=bool(r["gaps"][i] >= 0 and np.sign(r["gaps"][i] - c["own"]) == c["S"]), typ=r["typ"], nn_cm=float(np.linalg.norm(X - 100 * r["first"].reshape(-1), axis=1).min()),
                            own_nn_cm=own, speed=float(100 * np.linalg.norm(np.diff(P, axis=0), axis=1).max()), dx5=float(100 * r["first"][:, 0].sum())))
    ref = [(r, c["ref"]) for r, (n, c) in zip(R, key) if n == "alone"]
    diff = float(1000 * max(np.abs(x["path"][: min(len(x["path"]), len(y["path"]))] - y["path"][: min(len(x["path"]), len(y["path"]))]).max() for x, y in ref))
    nm = lambda k: f"{k[0]}|{k[1]}"
    pad = lambda x: np.pad(x, ((0, 251 - len(x)), (0, 0)), constant_values=np.nan).astype(np.float32)
    np.savez_compressed(out / f"{a.name}.npz", w=w, **{f"mu_{nm(k)}": lib[k]["mu"] for k in SK}, **{f"sd_{nm(k)}": lib[k]["sd"] for k in SK},
                        **{f"b4mu_{nm(k)}": L0[k]["mu"] for k in SK}, **{f"b4sd_{nm(k)}": L0[k]["sd"] for k in SK}, **{f"allmu_{S}": LA[S]["mu"] for S in (-1, 1)},
                        **{f"allsd_{S}": LA[S]["sd"] for S in (-1, 1)}, **{f"elite_{nm(k)}": elite[k] for k in SK},
                        **{f"path_{n}": np.stack([pad(r["path"]) for r, (m, _) in zip(R, key) if m == n]) for n in ARMS}, t0=np.array([r["t0"] for r, (m, _) in zip(R, key) if m == "alone"]))
    res = dict(name=a.name, args=vars(a), base_success=base_ok, episodes=COUNT["done"], b4_n={nm(k): L0[k]["n"] for k in SK}, refine=log,
               settings={f"{k}|{nm(s)}": v for (k, s), v in best.items()}, tune={f"{k}|{nm(s)}": {str(v): float(np.mean(g)) for v, g in t.items()} for (k, s), t in tab.items()},
               match_cm={nm(k): 100 * v for k, v in match.items()}, repeat_diff_mm=diff, repeat_same=float(np.mean([x["gaps"] == y["gaps"] and x["success"] == y["success"] for x, y in ref])),
               arms=rows, seconds=time.monotonic() - t0)
    (out / f"{a.name}.json").write_text(json.dumps(res))
    print("[noise_skills] " + a.name + " commanded gap and goal: " + ", ".join(f"{n} {np.mean([m['good'] for m in v]):.2f}" for n, v in rows.items()), flush=True)
    print(f"[noise_skills] {json.dumps({k: res[k] for k in ('name', 'base_success', 'episodes', 'seconds', 'repeat_diff_mm', 'repeat_same')})}", flush=True)


if __name__ == "__main__":
    main()
