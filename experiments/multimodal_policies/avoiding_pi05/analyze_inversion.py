"""avoiding_pi05 (inversion) step 3 (CPU): python -m experiments.multimodal_policies.avoiding_pi05.analyze_inversion --run runs/multimodal_policies/avoiding_pi05/inversion/full --out runs/multimodal_policies/avoiding_pi05/inversion/report"""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.multimodal_policies.avoiding_pi05.inversion_common import EDITS

POL = {"pi05": ["pi05"], "k2": [f"flow_s{s}_k2" for s in range(3)], "k40": [f"flow_s{s}" for s in range(3)]}
LABEL = {"pi05": "pi0.5 (VLA)", "k2": "small policy, 2,000 steps (3 seeds)", "k40": "small policy, 40,000 steps (3 seeds)"}
MAX_ERR = .2


def auc(score, y):
    s, y = np.asarray(score, float), np.asarray(y, bool)
    if y.all() or not y.any():
        return np.nan
    d = s[y][:, None] - s[~y][None]
    return float((d > 0).mean() + .5 * (d == 0).mean())


def loo_acc(X, y):
    """Nearest class mean, leave one out."""
    n1, n0, s1, s0 = y.sum(), (~y).sum(), X[y].sum(0), X[~y].sum(0)
    m1 = (s1 - X * y[:, None]) / (n1 - y)[:, None]
    m0 = (s0 - X * ~y[:, None]) / (n0 - ~y)[:, None]
    return float(((((X - m0) ** 2).sum(1) > ((X - m1) ** 2).sum(1)) == y).mean())


def r2_line_step(p, m):
    """R2 of m on p: a straight line, and two levels with the best threshold."""
    tot = ((m - m.mean()) ** 2).sum()
    line = np.corrcoef(p, m)[0, 1] ** 2
    v = m[np.argsort(p)]
    c, n = np.cumsum(v), len(v)
    k = np.arange(1, n)
    between = c[:-1] ** 2 / k + (c[-1] - c[:-1]) ** 2 / (n - k) - c[-1] ** 2 / n
    return float(line), float(between.max() / tot)


def one(path, rng):
    d = {k: v for k, v in np.load(path).items()}
    row, y, demo, cm, zero = d["row"], d["right"].astype(bool), d["demo"], d["cm_per_unit"], d["zero"]
    move = lambda x: ((x[..., 0] - zero[0]) * cm[0]).sum(-1)       # x motion of a chunk, cm
    Z = d["z_demo"].reshape(len(row), -1).astype(float)
    ok = d["err_demo"] < MAX_ERR
    r = dict(n=int(len(row)), dropped=int((~ok).sum()), err_demo=float(np.median(d["err_demo"])), err_own=float(np.median(d["err_own"])),
             size_demo=float(np.median((d["z_demo"] ** 2).mean((1, 2)))), size_own=float(np.median((d["z_own"] ** 2).mean((2, 3)))),
             size_wrong=float(np.median((d["z_wrong"] ** 2).mean((1, 2))[d["err_wrong"] < MAX_ERR])), checks=json.loads(str(d["checks"])))
    # M1: the start, one observation
    a = (row == 0) & ok
    r["m1"] = loo_acc(Z[a], y[a])
    null = np.array([loo_acc(Z[a], rng.permutation(y[a])) for _ in range(2000)])
    r["m1_p"], r["m1_n"] = float((1 + (null >= r["m1"]).sum()) / 2001), int(a.sum())
    r["m1_action"] = loo_acc(d["x_demo"][a].reshape(a.sum(), -1).astype(float), y[a])
    # M2: direction from the other two rows
    W = {}
    diff = lambda s: Z[s & y].mean(0) - Z[s & ~y].mean(0)
    r["m2_rows"] = []
    for k in range(3):
        w = np.mean([diff(ok & (row == j)) for j in range(3) if j != k], 0)
        W[k] = diff(ok & (row == k))
        s = ok & (row == k)
        r["m2_rows"].append(auc(Z[s] @ w, y[s]))
    r["m2"] = float(np.mean(r["m2_rows"]))
    r["m2_same_row"] = [auc_loo(Z[ok & (row == k)], y[ok & (row == k)]) for k in range(3)]
    c = lambda u, v: float(u @ v / np.linalg.norm(u) / np.linalg.norm(v))
    r["w_cos_rows"] = [c(W[0], W[1]), c(W[0], W[2]), c(W[1], W[2])]
    H = d["z_demo"].shape[1]
    r["w_share_x"] = [float((W[k].reshape(H, 2)[:, 0] ** 2).sum() / (W[k] ** 2).sum()) for k in range(3)]
    # M3: swap
    ms, mx = move(d["x_samp"]), move(d["x_swap"])
    med = np.median(ms, 1)
    sr = d["swap_right"].astype(bool)
    g = mx > med[:, None]
    r["m3_rows"] = [float(g[row == k][:, sr].mean() - g[row == k][:, ~sr].mean()) for k in (1, 2)]
    r["m3"] = float(np.mean(r["m3_rows"]))
    r["m3_cm"] = float(np.median(mx[row > 0][:, sr].mean(1) - mx[row > 0][:, ~sr].mean(1)))
    # M4: the direction of ordinary noise that goes with x motion
    N = d["noise"].reshape(len(d["noise"]), -1).astype(float)
    r["m4_rows"] = [float(np.median([c(W[k], (N - N.mean(0)).T @ (ms[i] - ms[i].mean())) for i in np.flatnonzero(row == k)])) for k in range(3)]
    # M5: edits
    dz = (d["z_edit"] - d["z_own"][:, :1]).astype(float)
    good = (d["err_edit"] < .5).all(1) & ((row > 0) | (np.arange(len(row)) == np.flatnonzero(row == 0)[0]))      # the start state counts once
    dz, dm = dz[good], demo[good]
    U = dz.reshape(len(dz), 4, -1)
    U /= np.linalg.norm(U, axis=2, keepdims=True)
    hit = []
    for q in np.unique(dm):
        C = U[dm != q].mean(0)
        hit += list((np.einsum("njd,kd->njk", U[dm == q], C / np.linalg.norm(C, axis=1, keepdims=True)).argmax(-1) == np.arange(4)).ravel())
    r["m5"], r["m5_n"] = float(np.mean(hit)), int(len(dz))
    r["m5_share"] = {e: float(np.median((dz[:, j, :, ax] ** 2).sum(1) / (dz[:, j] ** 2).sum((1, 2)))) for j, (e, ax, _) in enumerate(EDITS)}
    # shape at the start: ordinary noises on the direction found from the demos
    i0 = np.flatnonzero(row == 0)[0]
    w = W[0] / np.linalg.norm(W[0])
    r["shape_line"], r["shape_step"] = r2_line_step(N @ w, ms[i0])
    r["start_right_share"] = float((ms[i0] > 0).mean())
    return r, dict(proj_demo=Z[a] @ w, move_demo=move(d["x_demo"][a]), y=y[a], proj_s=N @ w, move_s=ms[i0], rows=[(Z[ok & (row == k)] @ np.mean([diff(ok & (row == j)) for j in range(3) if j != k], 0), y[ok & (row == k)]) for k in range(3)])


def auc_loo(X, y):
    s = np.array([X[i] @ (X[np.arange(len(y)) != i][y[np.arange(len(y)) != i]].mean(0) - X[np.arange(len(y)) != i][~y[np.arange(len(y)) != i]].mean(0)) for i in range(len(y))])
    return auc(s, y)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    R, F = {}, {}
    for k, names in POL.items():
        rs = []
        for nm in names:
            if (run / f"{nm}.npz").exists():
                r, f = one(run / f"{nm}.npz", np.random.default_rng(0))
                rs.append(r)
                F.setdefault(k, f)
        if not rs:
            continue
        avg = lambda q: (np.mean([x[q] for x in rs], 0).tolist() if not isinstance(rs[0][q], dict) else {e: float(np.mean([x[q][e] for x in rs])) for e in rs[0][q]})
        m = {q: avg(q) for q in rs[0] if q != "checks"}
        m["m1_p"] = max(x["m1_p"] for x in rs)
        c1, c2, c3 = m["m1"] >= .8 and m["m1_p"] < .01, m["m2"] >= .75, m["m3"] >= .30
        m["verdict"] = "regular" if c1 and c2 and c3 else "regular at one state, not shared" if c1 and not c2 and not c3 else "regular at one state, partly shared" if c1 else "not regular"
        R[k] = dict(mean=m, seeds=rs)
    json.dump(R, open(out / "inversion.json", "w"), indent=1)
    f2, ls = (lambda x: f"{x:.2f}"), (lambda v: " / ".join(f"{x:.2f}" for x in v))
    rows = [("states inverted (dropped: round trip > 0.2)", lambda m: f"{m['n']:.0f} ({m['dropped']:.0f})"), ("round-trip error, demo chunk / own chunk", lambda m: f"{m['err_demo']:.3f} / {m['err_own']:.3f}"),
            ("noise size: demo / own / wrong chunk (ordinary = 1)", lambda m: f"{m['size_demo']:.2f} / {m['size_own']:.2f} / {m['size_wrong']:.2f}"),
            ("**M1** side read from the noise at the start (chance 0.50)", lambda m: f"{m['m1']:.2f} (p = {m['m1_p']:.4f})"), ("the same read from the action chunk itself", lambda m: f2(m["m1_action"])),
            ("**M2** direction from the other two rows, AUC (mean; row 1 / 2 / 3)", lambda m: f"{m['m2']:.2f} ({ls(m['m2_rows'])})"), ("direction from the same row, AUC (leave one demo out)", lambda m: ls(m["m2_same_row"])),
            ("cos between the rows' directions (1-2 / 1-3 / 2-3)", lambda m: ls(m["w_cos_rows"])), ("share of the direction on the x dim of the noise, row 1 / 2 / 3", lambda m: ls(m["w_share_x"])),
            ("**M3** swap: right noise − left noise, share going right (row 2 / 3)", lambda m: f"{m['m3']:+.2f} ({m['m3_rows'][0]:+.2f} / {m['m3_rows'][1]:+.2f}), {m['m3_cm']:+.1f} cm"),
            ("**M4** cos with the direction of ordinary noise, row 1 / 2 / 3", lambda m: ls(m["m4_rows"])), ("**M5** 4 edits told apart (chance 0.25)", lambda m: f2(m["m5"])),
            ("share of the noise change on the edited dim, +x / −x / +y / −y", lambda m: ls(m["m5_share"].values())), ("shape at the start: R² line / two levels", lambda m: f"{m['shape_line']:.2f} / {m['shape_step']:.2f}"),
            ("ordinary noises that go right at the start", lambda m: f2(m["start_right_share"])), ("**rule**", lambda m: f"**{m['verdict']}**")]
    L = ["# avoiding_pi05 (inversion): noise recovered by inversion on D3IL Avoiding (two ways at one state)", "", "| | " + " | ".join(LABEL[k] for k in R) + " |", "|---|" + "---:|" * len(R)]
    L += [f"| {t} | " + " | ".join(fn(R[k]["mean"]) for k in R) + " |" for t, fn in rows]
    L += ["", "Checks: " + "; ".join(f"{k}: {x['checks']}" for k in R for x in R[k]["seeds"]), "", "Rule: M1 >= 0.80 with p < 0.01, M2 >= 0.75, M3 >= 0.30 (DESIGN.md)."]
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    np.save(out / "fig_data.npy", F, allow_pickle=True)


if __name__ == "__main__":
    main()
