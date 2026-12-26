"""noise_skills (map) analysis: where in noise space are the noises of each gap, and is the direction shared between states?

    python -m experiments.multimodal_policies.noise_skills.analyze_map --root runs/multimodal_policies/noise_skills/map --out runs/multimodal_policies/noise_skills/map/report
"""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.multimodal_policies.avoiding.sim import LEVEL_Y, OBST

MODES = ("one", "held")
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
corr = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0 else np.nan
m3 = lambda v: f"{np.nanmean(v):.2f} ({' / '.join(f'{x:.2f}' for x in v)})"


def cv_lin(F, y, folds=5):
    """Cross-validated prediction of y (n,) or one-hot (n, c) from F by least squares."""
    idx, P = np.arange(len(F)) % folds, np.zeros_like(y, float)
    for f in range(folds):
        tr, te = idx != f, idx == f
        X = np.c_[F[tr], np.ones(tr.sum())]
        P[te] = np.c_[F[te], np.ones(te.sum())] @ np.linalg.lstsq(X, y[tr], rcond=None)[0]
    return P


def per_policy(z):
    Z, S = z["Z"], len(z["st_L"])
    F = Z - Z.mean(0)
    st = {}
    for s in range(S):
        for m, mode in enumerate(MODES):
            i = np.flatnonzero((z["sid"] == s) & (z["mode"] == m) & z["valid"])
            L = int(z["st_L"][s])
            ok = np.isfinite(z["xcross"][i])
            k, x, g = z["k"][i][ok], 100 * z["xcross"][i][ok], z["gaps"][i][ok, L]
            vals, cnt = np.unique(g, return_counts=True)
            b = F[k].T @ (x - x.mean()) / len(k)
            px = cv_lin(F[k], x)
            oh = (g[:, None] == vals[None]).astype(float)
            acc = float((vals[cv_lin(F[k], oh).argmax(1)] == g).mean()) if len(vals) > 1 else 1.0
            st[s, mode] = dict(L=L, k=k, x=x, g=g, modal=int(vals[cnt.argmax()]), second=float(1 - cnt.max() / cnt.sum()), b=b, n=len(k),
                               shares={int(v): float(c / cnt.sum()) for v, c in zip(vals, cnt)}, reached=float(ok.mean()),
                               collided=float(z["collided"][i].mean()), col=z["collided"][i][ok], r2=float(1 - ((x - px) ** 2).mean() / x.var()) if x.var() > 0 else np.nan,
                               acc=acc, base=float(cnt.max() / cnt.sum()), sd=float(x.std()), ngaps=L + 2)
        i = np.flatnonzero((z["sid"] == s) & (z["mode"] == 2) & z["valid"] & np.isfinite(z["xcross"]))
        x, k = 100 * z["xcross"][i], z["k"][i]
        gm = [x[k == q] for q in np.unique(k) if (k == q).sum() > 1]
        w = np.mean([v.var(ddof=1) for v in gm])
        bt = np.var([v.mean() for v in gm], ddof=1) - w / np.mean([len(v) for v in gm])
        st[s, "later"] = float(np.clip(bt / (bt + w), 0, 1)) if bt + w > 0 else np.nan
    return st, S, Z


def shared(st, S, s, mode, how):
    L = st[s, mode]["L"]
    o = [t for t in range(S) if t != s and ((st[t, mode]["L"] == L) if how == "row" else (st[t, mode]["L"] != L))]
    return unit(np.mean([unit(st[t, mode]["b"]) for t in o], 0)) if o else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="runs/multimodal_policies/noise_skills/map")
    p.add_argument("--out", default="runs/multimodal_policies/noise_skills/map/report")
    a = p.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise SystemExit(f"{out}/summary.json exists; use a new --out")
    names = sorted(f.stem for f in (root / "data").glob("*.npz"))
    D = {n: np.load(root / "data" / f"{n}.npz") for n in names}
    info = {n: json.load(open(root / "data" / f"{n}.json")) for n in names}
    P = {n: per_policy(D[n]) for n in names}
    plain = np.zeros((16, 2))
    plain[:, 0] = 0.25
    plain = plain.reshape(-1)
    b3 = {n: np.load(f"runs/multimodal_policies/avoiding/shared_direction/{n}.npz")["W"][0] for n in names if Path(f"runs/multimodal_policies/avoiding/shared_direction/{n}.npz").exists()}
    BINS = [(-9, -1.5), (-1.5, -0.5), (-0.5, 0.5), (0.5, 1.5), (1.5, 9)]
    T, dose, rule = {}, {}, {}
    for L in range(3):
        for mode in MODES:
            rows, pool = [], {how: [] for how in ("row", "rows", "plain", "b3")}
            for n in names:
                st, S, Z = P[n]
                ss = [s for s in range(S) if st[s, mode]["L"] == L]
                q = dict(second=np.mean([st[s, mode]["second"] for s in ss]), sd=np.mean([st[s, mode]["sd"] for s in ss]), r2=np.nanmean([st[s, mode]["r2"] for s in ss]),
                         acc=np.mean([st[s, mode]["acc"] for s in ss]), base=np.mean([st[s, mode]["base"] for s in ss]), collided=np.mean([st[s, mode]["collided"] for s in ss]),
                         reached=np.mean([st[s, mode]["reached"] for s in ss]), later=np.nanmean([st[s, "later"] for s in ss]), states=len(ss))
                U = unit(np.array([st[s, mode]["b"] for s in ss]))
                q["cos_row"] = float(np.median((U @ U.T)[np.triu_indices(len(ss), 1)])) if len(ss) > 1 else np.nan
                O = unit(np.array([st[s, mode]["b"] for s in range(S) if st[s, mode]["L"] != L]))
                q["cos_rows"] = float(np.median(U @ O.T))
                q["cos_plain"] = float(np.median(U @ plain))
                q["cos_b3"] = float(np.median(U @ b3[n])) if n in b3 else np.nan
                for how in pool:
                    rs = []
                    for s in ss:
                        w = plain if how == "plain" else b3.get(n) if how == "b3" else shared(st, S, s, mode, how)
                        if w is None:
                            continue
                        e = st[s, mode]
                        pr = Z[e["k"]] @ w
                        rs.append(corr(pr, e["x"]))
                        pool[how].append((n, pr, e["g"] - e["modal"], e["col"], e["modal"], e["ngaps"]))
                    q[f"r_{how}"] = float(np.nanmean(rs)) if rs else np.nan
                rows.append(q)
            T[L, mode] = {k: [r[k] for r in rows] for k in rows[0]}
            how = "row" if L else "rows"
            dz, rl = [], {n: [0, 0, 0, 0] for n in names}
            for lo, hi in BINS:
                sh, co, nn = [], [], 0
                for n, pr, d, c, modal, ng in pool[how]:
                    m = (pr >= lo) & (pr < hi)
                    sh += list(d[m])
                    co += list(c[m])
                    if lo == -9 and modal > 0:
                        rl[n][0] += int((d[m] <= -1).sum()); rl[n][1] += int(m.sum())
                    if hi == 9 and modal < ng - 1:
                        rl[n][0] += int((d[m] >= 1).sum()); rl[n][1] += int(m.sum())
                    if lo == -9 or hi == 9:
                        rl[n][2] += int(c[m].sum()); rl[n][3] += int(m.sum())
                sh = np.array(sh)
                dz.append(dict(bin=f"{lo:g} to {hi:g}".replace("-9 to", "below").replace("1.5 to 9", "above 1.5"), n=len(sh), down=float((sh <= -1).mean()), same=float((sh == 0).mean()),
                               up=float((sh >= 1).mean()), collided=float(np.mean(co))))
            dose[L, mode] = dz
            moved = [rl[n][0] / max(1, rl[n][1]) for n in names]
            colx = [rl[n][2] / max(1, rl[n][3]) - c for n, c in zip(names, T[L, mode]["collided"])]
            r = T[L, mode][f"r_{how}"]
            rule[L, mode] = dict(r=r, moved=moved, extra_collisions=colx, tail_n=[rl[n][1] for n in names],
                                 passed=bool(np.nanmean(r) >= 0.5 and np.mean(moved) >= 0.6 and np.mean(colx) <= 0.10))
    W = [unit(np.mean([unit(P[n][0][s, "held"]["b"]) for s in range(P[n][1])], 0)) for n in names]
    between = [float(W[i] @ W[j]) for i in range(len(W)) for j in range(i + 1, len(W))]
    md = ["# noise_skills (map): at a decision point, does the noise say which gap the policy takes, and is that the same noise at every state?", "",
          f"Policies: {', '.join(names)} (avoiding, 2,000 training steps). At the step where the hand passes a row (row 1: the start) the policy re-plans with each of "
          f"{len(next(iter(D.values()))['Z'])} noises; outcome = gap of the next row. `one`: that noise for the first chunk only (5 steps). `held`: the same noise at every re-plan until the row is passed. "
          "Values: mean over the 3 trainings (each training in brackets).", "",
          "## Does the noise decide the gap?", "",
          "| next row | noise used | states per policy | second way (1 − share of the most frequent gap) | sd of the crossing x (cm) | crossing x explained by the noise (cross-validated R²) | gap predicted from the noise (cross-validated) | … always guessing the most frequent gap | collisions | share of the first noise against later re-plans |",
          "|---|---|---:|---|---|---|---|---|---|---|"]
    for (L, mode), t in T.items():
        md.append(f"| row {L + 1} | {mode} | {t['states'][0]} | {m3(t['second'])} | {m3(t['sd'])} | {m3(t['r2'])} | {m3(t['acc'])} | {m3(t['base'])} | {m3(t['collided'])} | " + (m3(t["later"]) if mode == "one" else "–") + " |")
    md += ["", "## Is the direction shared?", "", "Direction of a state = cov(noise, crossing x). Cosine 0 = unrelated. Correlations are measured on states that were not used for the direction.", "",
           "| next row | noise used | cosine between states of the row | cosine with states of other rows | cosine with avoiding's open-loop x direction | cosine with \"x entry of every noise row\" | correlation with the crossing x: direction from the other states of the row | … from the other rows | … avoiding's direction | … x entry of every row |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for (L, mode), t in T.items():
        md.append(f"| row {L + 1} | {mode} | " + " | ".join(m3(t[k]) for k in ("cos_row", "cos_rows", "cos_b3", "cos_plain", "r_row", "r_rows", "r_b3", "r_plain")) + " |")
    md += ["", f"Cosine of the mean direction between two trainings: {', '.join(f'{v:.2f}' for v in between)}.", "",
           "## What happens to the gap along the shared direction?", "",
           "Projection of the sampled noise on the shared direction (fitted on other states; row 1: on rows 2–3), in sigma. Gap shift is counted against the state's most frequent gap; "
           "\"toward +x\" is down in the figures. States of the 3 trainings pooled.", "",
           "| next row | noise used | projection (sigma) | n | one or more gaps toward −x | same gap | one or more gaps toward +x | collisions |", "|---|---|---|---:|---:|---:|---:|---:|"]
    for (L, mode), dz in dose.items():
        md += [f"| row {L + 1} | {mode} | {d['bin']} | {d['n']} | {d['down']:.2f} | {d['same']:.2f} | {d['up']:.2f} | {d['collided']:.2f} |" for d in dz]
    md += ["", "## Decision rule (ROADMAP section 4)", "",
           "| next row | noise used | 1. correlation ≥ 0.5 | 2. beyond ±1.5 sigma, gap moved the pushed way ≥ 0.60 (n per training) | 3. extra collisions ≤ 0.10 | passes |", "|---|---|---|---|---|---|"]
    for (L, mode), r in rule.items():
        md.append(f"| row {L + 1} | {mode} | {m3(r['r'])} | {m3(r['moved'])} (n {' / '.join(map(str, r['tail_n']))}) | {m3(r['extra_collisions'])} | **{'yes' if r['passed'] else 'no'}** |")
    md += ["", "## Sanity", "", f"- intervention state, largest difference between the episodes of one state (mm): {', '.join(f'''{info[n]['state_spread_mm']:.2f}''' for n in names)}",
           f"- episodes with a valid replay: {', '.join(f'''{info[n]['valid']:.3f}''' for n in names)}; policy alone, success of the 60 base episodes: {', '.join(f'''{info[n]['base_success']:.2f}''' for n in names)}",
           "", "![](fig_noise.png)", "", "![](fig_dose.png)"]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    js = lambda d: {f"row{k[0] + 1}|{k[1]}": v for k, v in d.items()}
    (out / "summary.json").write_text(json.dumps(dict(policies=names, table=js(T), dose=js(dose), rule=js(rule), between_trainings=between), indent=1))
    figures(out, D[names[0]], P[names[0]], dose)
    print("\n".join(md))


def figures(out, z, pp, dose):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "axes.titlesize": 9.5})
    st, S, Z = pp
    C = ["#257de0", "#f47230", "#00a383", "#7a5af8"]
    fig, ax = plt.subplots(3, 4, figsize=(17, 12.5))
    for L in range(3):
        ss = [s for s in range(S) if st[s, "held"]["L"] == L]
        s = max(ss, key=lambda q: st[q, "held"]["second"])
        e = st[s, "held"]
        w = shared(st, S, s, "held", "row" if L else "rows")
        F = Z - Z.mean(0)
        _, _, V = np.linalg.svd(F, full_matrices=False)
        a = ax[L, 0]
        i = np.flatnonzero((z["sid"] == s) & (z["mode"] == 1) & z["valid"])
        for x, y, r in OBST:
            a.add_patch(plt.Circle((y, x), r, color="#d63031"))
        for j in i:
            p, g = z["paths"][j], z["gaps"][j][L]
            a.plot(p[:, 1], p[:, 0], color=C[g] if g >= 0 else "#999999", lw=.6, alpha=.6)
        a.plot(z["s0"][i[0], 3], z["s0"][i[0], 2], "k*", ms=11, zorder=5)
        a.axvline(LEVEL_Y[L], color="#888", lw=.8, ls=":")
        a.set(xlim=(-0.33, 0.41), ylim=(0.84, 0.16), aspect="equal", xticks=[], yticks=[], ylabel=f"next row: row {L + 1}")
        a.set_title(f"paths of the {len(i)} noises from one state (star)\ncolour = gap of row {L + 1}; grey: collided before")
        for q, (xx, yy, tt, xl, yl) in enumerate([(F[e["k"]] @ V[0], F[e["k"]] @ V[1], "PCA of the raw noise (control: no preferred axis)", "PC 1", "PC 2"),
                                                 (Z[e["k"]] @ w, F[e["k"]] @ unit(V[0] - (V[0] @ w) * w), "same noises along the shared direction\n(direction fitted on other states)", "shared direction (sigma)", "an unrelated direction")]):
            a = ax[L, 1 + q]
            for g in sorted(set(e["g"])):
                a.scatter(xx[e["g"] == g], yy[e["g"] == g], s=14, color=C[g], label=f"gap {g + 1}")
            a.set(xlabel=xl, ylabel=yl)
            a.set_title(tt)
            a.legend(frameon=False, fontsize=8)
        a = ax[L, 3]
        a.scatter(Z[e["k"]] @ w, e["x"], s=14, c=[C[g] for g in e["g"]])
        a.set(xlabel="shared direction (sigma)", ylabel=f"x where the hand crosses row {L + 1} (cm)")
        a.set_title(f"crossing position against the projection (r = {corr(Z[e['k']] @ w, e['x']):.2f})")
    fig.suptitle(f"{str(z['Z'].shape[0])} noises at one decision point per row, noise held until the row is passed; training seed 0, the state of each row with the largest second way", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(out / "fig_noise.png", dpi=105)
    plt.close(fig)
    fig, ax = plt.subplots(2, 3, figsize=(14, 7), squeeze=False)
    for (L, mode), dz in dose.items():
        a, x = ax[MODES.index(mode), L], np.arange(len(dz))
        a.bar(x, [d["down"] for d in dz], color="#257de0", label="≥ 1 gap toward −x")
        a.bar(x, [d["same"] for d in dz], bottom=[d["down"] for d in dz], color="#cccccc", label="same gap")
        a.bar(x, [d["up"] for d in dz], bottom=[d["down"] + d["same"] for d in dz], color="#f47230", label="≥ 1 gap toward +x")
        a.plot(x, [d["collided"] for d in dz], "kx--", label="collisions")
        a.set_xticks(x, [f"{d['bin']}\nn={d['n']}" for d in dz], fontsize=7.5)
        a.set(ylim=(0, 1.05), xlabel="projection of the noise on the shared direction (sigma)")
        a.set_title(f"next row: row {L + 1}, noise {mode}")
        if L == 0 and mode == "one":
            a.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out / "fig_dose.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
