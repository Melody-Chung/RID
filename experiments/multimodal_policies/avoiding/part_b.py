"""avoiding part B for one policy: "pass row L through the neighbouring gap", noise against residual.

Strengths and variants are tuned on calibration streams (2000+), separately for early and late commands; the test uses other
streams (0+), 3 rows x 2 timings per stream.

    python -m experiments.multimodal_policies.avoiding.part_b --model runs/multimodal_policies/avoiding/models/flow_s0.pt --out runs/multimodal_policies/avoiding/part_b
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from experiments.multimodal_policies.avoiding.common import CELLS, base_episodes, command, fit_direction, measures, obeyed, replan_states
from experiments.multimodal_policies.avoiding.policy import Policy, noise
from experiments.multimodal_policies.avoiding.rollout import EXEC, run, set_component
from experiments.multimodal_policies.avoiding.sim import Pool

C_IN, C_OUT = (0.5, 1.0, 1.5, 2.0), (3.0, 4.0, 6.0)
GRID = dict(noise=C_IN + C_OUT, jump=(0.015, 0.03, 0.05, 0.075, 0.10, 0.14), ramp=(0.015, 0.03, 0.05, 0.075, 0.10, 0.14),
            ctrl=(0.003, 0.006, 0.0125, 0.025, 0.05), best8=(0.0,))
RESID = ("jump", "ramp", "ctrl")


def spec(cmd, timing, kind, until, v):
    e = dict(stream=cmd["stream"], L=cmd["L"], timing=timing, S=cmd["S"], xt=cmd["xt"], gap=cmd["gap"], arm=kind, until=until)
    e["c" if kind in ("noise", "random") else "d"] = v
    return e


def pad(rs, key):
    return np.array([np.pad(r[key], ((0, 251 - len(r[key])), (0, 0)), constant_values=np.nan) for r in rs], np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", default="runs/multimodal_policies/avoiding/part_b")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--cal", type=int, default=12)
    p.add_argument("--workers", type=int, default=22)
    p.add_argument("--thin", type=int, default=1, help="smoke: keep every n-th strength of each grid")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pol, pool, t0 = Policy(a.model), Pool(a.workers), time.monotonic()
    grid = {k: v[:: a.thin] for k, v in GRID.items()}
    res = dict(name=pol.name, args=vars(a))
    cal, res["cal_base"], _ = base_episodes(pool, pol, 2000 + np.arange(3 * a.cal), a.cal)
    test, res["test_base"], _ = base_episodes(pool, pol, np.arange(2 * a.episodes), a.episodes)
    st = replan_states(list(cal.values()))
    w, res["direction_agreement"] = fit_direction(pol, st[:: max(1, len(st) // 80)])
    # sanity: a command of strength 0 leaves the base episode unchanged
    some = list(test)[:6]
    Z0 = run(pool, pol, [spec(command(s, test[s], 0), "early", "jump", "pass", 0.0) for s in some], w)
    res["zero_command_diff_mm"] = float(1000 * max(np.abs(r["path"][:n] - test[s]["path"][:n]).max()
                                                   for r, s in zip(Z0, some) for n in [min(len(r["path"]), len(test[s]["path"]))]))
    # ---- tuning
    sets = [(k, u, v) for k, g in grid.items() for u in ("first", "pass") for v in g]
    cmds = {s: [command(s, b, L) for L in range(3)] for s, b in cal.items()}
    eps = [spec(cmds[s][L], t, k, u, v) for t in ("early", "late") for k, u, v in sets for s in cal for L in range(3)]
    R = run(pool, pol, eps, w)
    n, tune, by = len(cal) * 3, {}, {}
    for i, (t, (k, u, v)) in enumerate((t, q) for t in ("early", "late") for q in sets):
        rs = R[i * n:(i + 1) * n]
        tune[f"{t}|{k}|{u}|{v:g}"] = float(np.mean([obeyed(r, eps[i * n + j]) and r["success"] for j, r in enumerate(rs)]))
        by[t, k, u, v] = (rs, eps[i * n:(i + 1) * n])
    tuned = {}
    for t in ("early", "late"):
        best = lambda k, ok=lambda v: True: max(((u, v) for kk, u, v in sets if kk == k and ok(v)),
                                                key=lambda q: (tune[f"{t}|{k}|{q[0]}|{q[1]:g}"], -q[1], q[0] == "first"))
        T = {k: best(k) for k in grid}
        T["noise_any"], T["noise"] = T["noise"], best("noise", lambda v: v <= 2.0)
        u, c = T["noise"]
        shift = []
        for r, e in zip(*by[t, "noise", u, c]):                    # matched residual: as far as the tuned noise push moves the hand
            if r["trig"]:
                z = noise([e["stream"]], r["trig"]["k"])[0]
                d, q = r["trig"]["des"][None], r["trig"]["cur"][None]
                shift.append(abs((pol(d, q, set_component(z[0], e["S"] * w, c)[None]) - pol(d, q, z))[0, :EXEC, 0].sum()))
        T["matched"] = (u, float(np.mean(shift)))
        T["best_resid"] = max(RESID, key=lambda k: tune[f"{t}|{k}|{T[k][0]}|{T[k][1]:g}"])
        tuned[t] = T
    res["tune"], res["tuned"] = tune, {t: {k: list(v) if isinstance(v, tuple) else v for k, v in T.items()} for t, T in tuned.items()}
    print(f"[avoiding] {pol.name}: tuned {res['tuned']} {time.monotonic() - t0:.0f}s", flush=True)
    # ---- test
    arms = ("new", "noise", "noise_any", "random", "best8", "matched", "jump", "ramp", "ctrl")
    eps, key = [], []
    for L, t in CELLS:
        T = tuned[t]
        for s, b in test.items():
            c = command(s, b, L)
            q = dict(new=dict(spec(c, t, "alone", "pass", 0.0), alt=500000 + s), noise=spec(c, t, "noise", *T["noise"]),
                     noise_any=spec(c, t, "noise", *T["noise_any"]), random=spec(c, t, "random", *T["noise"]), best8=spec(c, t, "best8", *T["best8"]),
                     matched=spec(c, t, "jump", *T["matched"]), **{k: spec(c, t, k, *T[k]) for k in RESID})
            for k in arms:
                eps.append(q[k])
                key.append((k, L, t, s, c))
    R = run(pool, pol, eps, w)
    pool.close()
    # distance of the executed first commanded chunk from the policy's own samples at that state (cm)
    Z = noise(np.arange(256) + 20000, 0)[:, 0]
    cloud = {}
    for r, (k, L, t, s, c) in zip(R, key):
        if k == "new" and r["trig"]:
            X = 100 * pol(np.repeat(r["trig"]["des"][None], 256, 0), np.repeat(r["trig"]["cur"][None], 256, 0), Z)[:, :EXEC].reshape(256, -1)
            D = np.linalg.norm(X[:, None] - X[None], axis=-1)
            np.fill_diagonal(D, np.inf)
            cloud[L, t, s] = (X, float(np.median(D.min(1))))
    res["arms"] = {k: [] for k in arms}
    for r, (k, L, t, s, c) in zip(R, key):
        m = dict(measures(r, c), L=L, timing=t, stream=s, S=c["S"], own=test[s]["gaps"][L], want=c["gap"])
        if r["first"] and (L, t, s) in cloud:
            X, own = cloud[L, t, s]
            m["nn_cm"] = float(np.linalg.norm(X - 100 * r["first"]["exec"].reshape(-1), axis=1).min())
            m["own_nn_cm"] = own
        res["arms"][k].append(m)
    idx = {k: [i for i, q in enumerate(key) if q[0] == k] for k in arms}
    np.savez_compressed(out / f"{pol.name}.npz", base=pad([test[q[3]] for q in key if q[0] == "new"], "path"), w=w,
                        **{f"{k}_path": pad([R[i] for i in v], "path") for k, v in idx.items()},
                        **{f"{k}_des": pad([R[i] for i in v], "des") for k, v in idx.items()},
                        **{f"{k}_trig": np.array([R[i]["trig"]["t"] if R[i]["trig"] else -1 for i in v]) for k, v in idx.items()})
    (out / f"{pol.name}.json").write_text(json.dumps(res))
    f = lambda k, t: np.mean([m["obey"] and m["success"] for m in res["arms"][k] if m["timing"] == t])
    print(f"[avoiding] {pol.name}: base {res['test_base']} zero-command diff {res['zero_command_diff_mm']:.3f} mm direction agreement "
          f"{res['direction_agreement']:.2f}; commanded gap and success, early / late: "
          + ", ".join(f"{k} {f(k, 'early'):.2f}/{f(k, 'late'):.2f}" for k in arms) + f" {time.monotonic() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
