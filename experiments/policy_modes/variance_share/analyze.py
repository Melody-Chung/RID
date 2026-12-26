"""variance_share S3 (CPU): noise share, Jacobian shape, reach and modes for pi0 / pi0.5-LIBERO on unseen and trained tasks.

    python -m experiments.policy_modes.variance_share.analyze --run runs/policy_modes/variance_share/full --out runs/policy_modes/variance_share/report
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from experiments.policy_modes.noise_diversity.analyze import ratio_pc1
from experiments.policy_modes.variance_share.common import CS, D, DIMS, SETS, Cm, demo_sd, draws

MN = {"pi0": "pi0-LIBERO", "pi05": "pi0.5-LIBERO"}
SN = {"unseen": "unseen tasks (libero_90)", "trained": "trained tasks (libero_10)"}
CELLS = [(m, s) for m in MN for s in SETS]
NEED = 4.0


def one_state(job):
    f, seed = job
    a, meta = np.load(f), json.load(open(str(f).replace(".npz", ".json")))
    cm, sd = Cm(), demo_sd()
    rng = np.random.default_rng(seed)
    r = dict(episode=meta["episode"], task=meta["task"], meta=meta)
    for key in ("ord", "trunc"):
        E = a[key] * a["scale"] + a["base"]                         # env actions (256, 8, 7)
        X = cm(E)
        C = np.cov(X.T)
        r[key] = dict(mean=(E.mean(0) / sd), var=(E.var(0, ddof=1) / sd ** 2), cm_mean=X.mean(0),
                      pc1=float(np.sqrt(np.linalg.eigvalsh(C)[-1])), sd=np.sqrt(np.diag(C)))
        if key == "ord":
            null = [ratio_pc1(rng.multivariate_normal([0, 0, 0], C, len(X))) for _ in range(400)]
            r["ratio"], r["null99"] = ratio_pc1(X), float(np.percentile(null, 99))
            lab = X @ np.linalg.eigh(C)[1][:, -1]
            g = (E[:, :, 6].mean(1) > 0).mean()
            r["cloud"] = X[:, :2] - X[:, :2].mean(0)
            r["grip_min"], r["range_cm"] = float(min(g, 1 - g)), float(np.ptp(lab))
    if "J" in a.files:
        J = a["J"].astype(np.float32)                               # (draws, H*32, 8, 7) normalized
        H = J.shape[1] // D
        Jn = J * a["scale"] / sd                                    # demo-sd units
        F = Jn[0].reshape(H * D, -1)
        E2 = (J[0] ** 2).sum((1, 2)).reshape(H, D)                  # in normalized units, like jacobian
        sv = np.linalg.svd(F, compute_uv=False)
        p = sv ** 2 / (sv ** 2).sum()
        Z = draws()[0][:, :H].reshape(256, -1)
        Y = (a["ord"] * a["scale"] / sd).reshape(256, -1)
        dY, P = Y - Y.mean(0), (Z - Z.mean(0)) @ F
        env0 = a["ord"][0] * a["scale"] + a["base"]
        G = np.einsum("nrk,rk,rk->kn", J[0][:, :, :3], cm.slope(env0), a["scale"][:, :3])      # (3, n) cm per unit noise
        U3 = np.random.default_rng(0).standard_normal((2000, 3))
        U3 /= np.linalg.norm(U3, axis=1, keepdims=True)
        push = cm(a["push"] * a["scale"] + a["base"])               # (2, 9, 8, 3)
        mv, unit = [], a["push_slope"] / np.linalg.norm(a["push_slope"], axis=1, keepdims=True)
        for q in range(2):
            mv.append([float(np.median((push[q, k] - push[q, 0]) @ unit[q])) for k in range(len(CS))])
        r["jac"] = dict(sv=sv[:20], n90=int(np.searchsorted(np.cumsum(p), 0.9) + 1), closure=float((F ** 2).sum() / Y.var(0, ddof=1).sum()),
                        r2=float(1 - ((dY - P) ** 2).sum() / (dY ** 2).sum()),
                        outside13=float(1 - E2[:10, :7].sum() / E2.sum()), padding=float(E2[:, 7:].sum() / E2.sum()),
                        late=float(E2[10:].sum() / E2.sum()), gain=float(np.linalg.norm(F)),
                        box=float(1.5 * np.abs(U3 @ G).sum(1).max()), slope=np.linalg.norm(a["push_slope"], axis=1), move=np.array(mv),
                        same_dim=float(sum((J[0][:, :, k].reshape(H, D, 8)[:, k] ** 2).sum() for k in range(7)) / (J[0] ** 2).sum()))
        if len(J) > 1:
            V = J.reshape(len(J), -1)
            V = V / np.linalg.norm(V, axis=1, keepdims=True)
            r["jac"]["draw_cos"] = float(np.median((V @ V.T)[np.triu_indices(len(V), 1)]))
    return r


def share(R, key, idx=None):
    R = R if idx is None else [R[i] for i in idx]
    w = np.mean([r[key]["var"] for r in R], 0)
    t = w + np.var([r[key]["mean"] for r in R], 0, ddof=1)
    return w.sum(0) / t.sum(0)                                      # per action dim, summed over the 8 rows


def cell(R):
    med = lambda v: float(np.median(list(v)))
    s = share(R, "ord")
    eps = sorted({r["episode"] for r in R})
    by = {e: [i for i, r in enumerate(R) if r["episode"] == e] for e in eps}
    rng = np.random.default_rng(0)
    boot = [np.median(share(R, "ord", [i for e in rng.choice(eps, len(eps)) for i in by[e]])) for _ in range(1000)]
    tasks = sorted({r["task"] for r in R})
    within = np.mean([share([r for r in R if r["task"] == t], "ord") for t in tasks], 0)
    pc = np.array([r["ord"]["pc1"] for r in R])
    two = [r["ratio"] > r["null99"] for r in R]
    J = [r["jac"] for r in R if "jac" in r]
    dc = [j["draw_cos"] for j in J if "draw_cos" in j]
    mv = np.median([j["move"] for j in J], 0)
    out = dict(n=len(R), share=s.tolist(), share_median=float(np.median(s)), share_ci=np.percentile(boot, [2.5, 97.5]).tolist(),
               share_within_task_median=float(np.median(within)), share_trunc_median=float(np.median(share(R, "trunc"))),
               sd_demo=np.sqrt(np.mean([r["ord"]["var"] for r in R], (0, 1))).tolist(),
               pc1=med(pc), pc1_trunc=med(r["trunc"]["pc1"] for r in R), move=med(np.linalg.norm(r["ord"]["cm_mean"]) for r in R),
               sigmas=med(NEED / pc), reach2=float((2 * pc >= NEED).mean()), modes=float(np.mean(two)),
               modes_2cm=float(np.mean([t and r["range_cm"] >= 4 for t, r in zip(two, R)])), grip_split=float(np.mean([r["grip_min"] >= .2 for r in R])),
               n_jac=len(J), gain=med(j["gain"] for j in J), n90=med(j["n90"] for j in J), closure=med(j["closure"] for j in J),
               r2=med(j["r2"] for j in J), outside13=med(j["outside13"] for j in J), padding=med(j["padding"] for j in J),
               late=med(j["late"] for j in J), same_dim=med(j["same_dim"] for j in J), box=med(j["box"] for j in J),
               box_ge4=float(np.mean([j["box"] >= NEED for j in J])), draw_cos=med(dc) if dc else None, n_draw=len(dc),
               sv=np.median([j["sv"] for j in J], 0).tolist(), slope=np.median([j["slope"] for j in J], 0).tolist(), push_move=mv.tolist(),
               push2=float(np.median([max(abs(j["move"][0][3]), abs(j["move"][0][4])) for j in J])),
               det=max(r["meta"].get("det", 0) for r in R), vs_openpi=max(r["meta"].get("vs_openpi", 0) for r in R),
               jacobian=[r["meta"][k] for r in R for k in ("jacobian", "exp13") if k in r["meta"]],
               fd=[r["meta"]["fd"] for r in R if "fd" in r["meta"]])
    if out["share_median"] <= .10 and out["reach2"] <= .10 and out["modes"] <= .05:
        out["verdict"] = "effectively v(o)"
    elif out["share_median"] >= .25 or out["reach2"] >= .5:
        out["verdict"] = "noise has room"
    else:
        out["verdict"] = "in between"
    return out


DIRECTED = (("largest of 256 random draws", lambda r: r["largest_of_256"]), ("ordinary values, signs lined up", lambda r: r["move"]["signs"]),
            ("every element at ±1.5, signs lined up", lambda r: r["move"]["box"]), ("push along one direction, sized for 4 cm", lambda r: r["move"]["push"]))


def clouds(a, R, col):
    """256 samples (x / y displacement) at the state with the median spread, one cloud per cell, side by side."""
    import matplotlib.pyplot as plt
    for j, (m, s) in enumerate(CELLS):
        v = np.array([r["ord"]["pc1"] for r in R[m, s]])
        X = R[m, s][int(np.argsort(v)[len(v) // 2])]["cloud"] + [17 * (j % 2), -9.5 * (j // 2)]
        a.add_patch(plt.Circle((17 * (j % 2), -9.5 * (j // 2)), NEED, fill=False, color="#333", lw=1, ls=":"))
        a.scatter(*X.T, s=7, color=col[m], alpha=.5, lw=0)
        a.text(17 * (j % 2) + 4.5, -9.5 * (j // 2), f"{MN[m]}\n{s}", ha="left", va="center", fontsize=8.5)
    a.set(xlim=(-4.6, 27), ylim=(-14, 4.4), aspect="equal", xticks=[], yticks=[])
    a.grid(False)
    for q in a.spines.values():
        q.set_visible(False)
    a.set_title("(e) Where 256 noises send the hand, state with the median spread\n(dotted circle: 4 cm around the mean)")


def figure(path, C, R, Q=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"pi0": "#257de0", "pi05": "#f47230"}
    ls = {"unseen": "--", "trained": "-"}
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec",
                         "axes.axisbelow": True, "axes.titlelocation": "left", "axes.titlesize": 10})
    fig, ax = plt.subplots(3, 2, figsize=(12.5, 12.6))
    lab = lambda m, s: f"{MN[m]}, {s}"
    a, w = ax[0, 0], 0.2
    for j, (m, s) in enumerate(CELLS):
        a.bar(np.arange(7) + (j - 1.5) * w, C[m, s]["share"], w * .92, color=col[m], alpha=1 if s == "trained" else .45, label=lab(m, s))
    a.axhline(.1, color="#333", lw=1, ls=":")
    a.text(6.45, .102, "10 % line of the rule", ha="right", va="bottom", fontsize=8)
    a.set_xticks(range(7), DIMS)
    a.set_ylabel("share of action variance from the noise")
    a.set_title("(a) How much of the action does the noise decide?")
    a.legend(frameon=False, fontsize=8)
    a = ax[0, 1]
    for m, s in CELLS:
        v = np.sort([NEED / r["ord"]["pc1"] for r in R[m, s]])
        a.plot(v, np.linspace(0, 1, len(v)), color=col[m], ls=ls[s], lw=2, label=f"{lab(m, s)} (median {np.median(v):.1f})")
    a.axvspan(0.9, 2, color="#00b894", alpha=.13, lw=0)
    a.text(1.35, .5, "inside\n2 sigma", ha="center", fontsize=8.5, color="#067a60")
    a.set_xscale("log")
    a.set_xlim(.9, 60)
    a.set_xticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
    a.set_xlabel("sigmas needed to move the hand 4 cm (easiest direction)")
    a.set_ylabel("share of states")
    a.set_title("(b) How far out must the noise go to steer?")
    a.legend(frameon=False, fontsize=8)
    a, o = ax[1, 0], np.argsort(CS)
    for m, s in CELLS:
        a.plot(CS[o], np.array(C[m, s]["push_move"][0])[o], color=col[m], ls=ls[s], marker="o", ms=4, lw=2, label=lab(m, s))
    a.axvspan(-2, 2, color="#00b894", alpha=.13, lw=0)
    for y in (NEED, -NEED):
        a.axhline(y, color="#333", lw=1, ls=":")
    a.text(-4, NEED - .12, "4 cm that steering needs", va="top", fontsize=8)
    a.set_xlabel("noise component c along the most effective direction (sigma)")
    a.set_ylabel("hand displacement over 8 steps (cm, median)")
    a.set_title("(c) Measured push (green: inside 2 sigma)")
    a = ax[1, 1]
    for m, s in CELLS:
        v = np.array(C[m, s]["sv"])
        a.plot(np.arange(1, len(v) + 1), v, color=col[m], ls=ls[s], marker="o", ms=3, lw=2, label=f"{lab(m, s)} (90 % in {C[m, s]['n90']:.0f})")
    a.set_xlabel("direction in noise space, strongest first")
    a.set_ylabel("change of the 8-step action per unit noise\n(in sd of the demonstrations' actions)")
    a.set_xticks([1, 5, 10, 15, 20])
    a.set_title("(d) Jacobian singular values: few directions matter")
    a.legend(frameon=False, fontsize=8)
    clouds(ax[2, 0], R, col)
    if Q:
        a = ax[2, 1]
        for j, (m, s) in enumerate(CELLS):
            v = [np.median([g(r) for r in Q[f"{m}_{s}"]]) for _, g in DIRECTED]
            p = np.arange(len(v)) + (j - 1.5) * w
            a.bar(p, v, w * .92, color=col[m], alpha=1 if s == "trained" else .45, label=lab(m, s))
            for x, y in zip(p, v):
                a.text(x, y + .08, f"{y:.1f}", ha="center", fontsize=7.5, color="#333", zorder=5, bbox=dict(fc="white", ec="none", pad=.6))
        a.axhline(NEED, color="#333", lw=1, ls=":")
        size = lambda k: "–".join(dict.fromkeys(f"{v:.2f}" for v in [f(np.median([r["typ"][k] for r in Q[f"{m}_{s}"]]) for m, s in CELLS) for f in (min, max)]))
        a.set_xticks(range(4), ["largest of\n256 random draws\nsize ≈ 1", "ordinary values,\nsigns lined up\nsize " + size("signs"),
                                "every element ±1.5,\nsigns lined up\nsize " + size("box"), "push meant for 4 cm,\none direction\nsize " + size("push")], fontsize=8)
        a.set_ylabel("hand displacement (cm, median)")
        a.set_title("(f) Random noise cannot steer, a deliberate push can (size = |z|²/n)")
        a.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=140)


def report(C, Q=None):
    f = lambda k, fmt: " | ".join(("-" if C[c][k] is None else format(C[c][k], fmt)) for c in CELLS)
    md = ["# variance_share: how concentrated is the noise → action map of LIBERO VLAs for in-distribution noise?", "",
          "256 noises per state; first 8 executed steps; hand displacement in cm (vlm_planner mapper). Medians over states.", "",
          "| | " + " | ".join(f"{MN[m]}, {SN[s]}" for m, s in CELLS) + " |", "|---|" + "---:|" * 4,
          "| states / with Jacobian | " + " | ".join(f"{C[c]['n']} / {C[c]['n_jac']}" for c in CELLS) + " |",
          f"| **noise share of action variance** (median over action dims) | {f('share_median', '.3f')} |",
          "| 95 % interval (bootstrap over episodes) | " + " | ".join("{:.3f}–{:.3f}".format(*C[c]["share_ci"]) for c in CELLS) + " |",
          f"| noise share inside one task | {f('share_within_task_median', '.3f')} |",
          f"| noise share, noise cut to ±2 | {f('share_trunc_median', '.3f')} |",
          f"| spread of the hand: PC1 sd (cm) | {f('pc1', '.2f')} |", f"| same, noise cut to ±2 | {f('pc1_trunc', '.2f')} |",
          f"| mean motion (cm) | {f('move', '.2f')} |",
          f"| **sigmas needed for 4 cm** | {f('sigmas', '.1f')} |", f"| **states with 4 cm inside 2 sigma** | {f('reach2', '.0%')} |",
          f"| measured move at c = ±2 along the best direction (cm) | {f('push2', '.2f')} |",
          f"| largest move inside a ±1.5 box, linear estimate (cm) | {f('box', '.1f')} |", f"| states where that box reaches 4 cm | {f('box_ge4', '.0%')} |",
          f"| **states with two motion clusters beyond a Gaussian** (1 % expected by chance) | {f('modes', '.1%')} |",
          f"| of these, with samples spanning ≥ 4 cm | {f('modes_2cm', '.1%')} |", f"| states with a gripper split ≥ 20 % | {f('grip_split', '.0%')} |",
          f"| Jacobian: directions holding 90 % | {f('n90', '.0f')} |", f"| Jacobian: share on the matching action dim | {f('same_dim', '.2f')} |",
          f"| Jacobian: ‖J‖² / sample variance (1 = explains all) | {f('closure', '.2f')} |", f"| R² of the linear prediction | {f('r2', '.2f')} |",
          f"| cosine between Jacobians at different noises | {f('draw_cos', '.2f')} |", f"| share of ‖J‖² that jacobian's block missed | {f('outside13', '.2f')} |",
          "| of which padding dims / rows ≥ 10 | " + " | ".join(f"{C[c]['padding']:.2f} / {C[c]['late']:.2f}" for c in CELLS) + " |",
          "| **verdict (rule fixed before the run)** | " + " | ".join(f"**{C[c]['verdict']}**" for c in CELLS) + " |", "",
          "## Noise share per action dim", "", "| | " + " | ".join(DIMS) + " |", "|---|" + "---:|" * 7]
    md += [f"| {MN[m]}, {s} | " + " | ".join(f"{x:.3f}" for x in C[m, s]["share"]) + " |" for m, s in CELLS]
    if Q:
        q = lambda g, fmt: " | ".join(format(np.median([g(r) for r in Q[f"{m}_{s}"]]), fmt) for m, s in CELLS)
        md += ["", "## Can a chosen noise move the hand 4 cm? (add-on after the main run, 30 states per column)", "",
               "Measured median motion in cm along the hand direction that noise moves most; in brackets: size of the noise |z|²/n (1 = ordinary), share of states ≥ 4 cm.", "",
               "| noise | " + " | ".join(f"{MN[m]}, {s}" for m, s in CELLS) + " |", "|---|" + "---:|" * 4]
        for (t, g), k in zip(DIRECTED, (None, "signs", "box", "push")):
            c = []
            for m, s in CELLS:
                rs = Q[f"{m}_{s}"]
                c.append(f"{np.median([g(r) for r in rs]):.2f} ({1 if k is None else np.median([r['typ'][k] for r in rs]):.2f}, {np.mean([g(r) >= NEED for r in rs]):.0%})")
            md.append(f"| {t} | " + " | ".join(c) + " |")
        md.append(f"| sigmas of that push | {q(lambda r: r['sigmas'], '.1f')} |")
    md += ["", "## Sanity", "", "- same noise twice: max difference " + ", ".join(f"{C[c]['det']:.2g}" for c in CELLS),
           "- our sampler vs OpenPI's, executed rows: max " + ", ".join(f"{C[c]['vs_openpi']:.3f}" for c in CELLS),
           "- jacobian block recomputed: " + "; ".join(f"cos {x['cos']:.3f}, norm ratio {x['norm_ratio']:.3f}" for c in CELLS for x in C[c]["jacobian"]),
           "- exact Jacobian vs finite differences along random directions (cos, size ratio): "
           + "; ".join(f"{x['cos']:.3f}, {x['ratio']:.3f}" for c in CELLS for x in C[c]["fd"]), "", "![](fig_variance_share.png)"]
    return "\n".join(md) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="runs/policy_modes/variance_share/full")
    p.add_argument("--out", default="runs/policy_modes/variance_share/report")
    p.add_argument("--directed", default="runs/policy_modes/variance_share/directed.json")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise SystemExit(f"{out}/summary.json exists; use a new --out")
    R, C = {}, {}
    with ProcessPoolExecutor(12) as ex:
        for m, s in CELLS:
            fs = sorted(Path(a.run, f"{m}_{s}").glob("s*.npz"))
            R[m, s] = list(ex.map(one_state, [(f, i) for i, f in enumerate(fs)]))
            C[m, s] = cell(R[m, s])
    Q = json.load(open(a.directed)) if Path(a.directed).exists() else None
    figure(out / "fig_variance_share.png", C, R, Q)
    (out / "summary.json").write_text(json.dumps({f"{m}_{s}": C[m, s] for m, s in CELLS} | {"directed": Q}, indent=1))
    (out / "summary.md").write_text(report(C, Q))
    print(report(C, Q))


if __name__ == "__main__":
    main()
