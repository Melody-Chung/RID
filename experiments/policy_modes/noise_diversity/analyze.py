"""noise_diversity S3: the same noise-diversity metrics for pi0-DROID, pi0.5-DROID (this exp) and pi0-LIBERO (jacobian data).

Usage: python -m experiments.policy_modes.noise_diversity.analyze --root runs/policy_modes/noise_diversity/finetuned --libero runs/noise_action_map/jacobian/collect \
          --probe rid/assets/pi0_libero_mapper.json
Writes <root>/report/summary.md, summary.json, fig_diversity.png
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from rid.droid_data import fk

H_EXEC, K_CMP = 8, 32


# ------------------------------------------------------------------ per-state metrics
def kmeans2(D, iters=20):
    c = D - D.mean(0)
    u = np.linalg.svd(c, full_matrices=False)[2][0]
    lab = (c @ u > 0).astype(int)
    for _ in range(iters):
        if lab.min() == lab.max():
            break
        mu = np.stack([D[lab == k].mean(0) for k in (0, 1)])
        new = np.argmin(((D[:, None] - mu[None]) ** 2).sum(-1), 1)
        if (new == lab).all():
            break
        lab = new
    return lab


def ratio_pc1(D):
    """1-D 2-means along PC1: centre gap / pooled within sd (Gaussian K=32 gives ~2.7)."""
    c = D - D.mean(0)
    x = c @ np.linalg.svd(c, full_matrices=False)[2][0]
    lab = kmeans2(x[:, None])
    if lab.min() == lab.max() or min(lab.mean(), 1 - lab.mean()) < 0.2:
        return 0.0
    m0, m1 = x[lab == 0].mean(), x[lab == 1].mean()
    w = np.sqrt((((x[lab == 0] - m0) ** 2).sum() + ((x[lab == 1] - m1) ** 2).sum()) / len(x))
    return float(abs(m1 - m0) / (w + 1e-9))


def _null_p99(n=3000, seed=1):
    r = np.random.default_rng(seed)
    return float(np.percentile([ratio_pc1(r.standard_normal((K_CMP, 3)) * [1.0, 0.6, 0.3]) for _ in range(n)], 99))


NULL_P99 = _null_p99()


def state_metrics(D, g, Zf, rng):
    """D (K, 3) cm displacement, g (K,) +-1 gripper, Zf (K, F) noise features."""
    K = len(D)
    c = D - D.mean(0)
    sv = np.linalg.svd(c, full_matrices=False)[1]
    pc1 = float(sv[0] / np.sqrt(K - 1))
    motion = float(np.linalg.norm(D.mean(0)))
    gmin = float(min((g > 0).mean(), (g <= 0).mean()))
    if gmin >= 0.2:
        lab, kind = (g > 0).astype(int), "gripper"
    else:
        lab, kind = kmeans2(D), "motion"
    minority = float(min(lab.mean(), 1 - lab.mean()))
    gap = ratio = 0.0
    if 0 < lab.mean() < 1:
        mu = np.stack([D[lab == k].mean(0) for k in (0, 1)])
        gap = float(np.linalg.norm(mu[0] - mu[1]))
        within = np.sqrt(np.mean([((D[lab == k] - mu[k]) ** 2).sum(1).mean() for k in (0, 1)]) / 3)
        ratio = float(gap / (within + 1e-9))
    r1 = ratio_pc1(D)
    choice = minority >= 0.2 and (kind == "gripper" or gap >= 2.0)
    choice_sf = (kind == "gripper" and minority >= 0.2) or r1 > NULL_P99
    sep = maj = None
    if choice:
        # 4-fold nearest-centroid classifier: noise -> mode
        idx = rng.permutation(K)
        hits = 0
        for f in range(4):
            te = idx[f::4]
            tr = np.setdiff1d(idx, te)
            if lab[tr].min() == lab[tr].max():
                hits += int((lab[te] == lab[tr][0]).sum())
                continue
            mu = np.stack([Zf[tr][lab[tr] == k].mean(0) for k in (0, 1)])
            pred = np.argmin(((Zf[te][:, None] - mu[None]) ** 2).sum(-1), 1)
            hits += int((pred == lab[te]).sum())
        sep, maj = hits / K, max(lab.mean(), 1 - lab.mean())
    return dict(pc1=pc1, motion=motion, rel=pc1 / motion if motion > 1.0 else None, gmin=gmin, choice=bool(choice),
                choice_sf=bool(choice_sf), kind=kind, gap=gap, ratio=r1, sep=sep, maj=maj)


def jac_metrics(Js, Jb):
    """Js, Jb: (R_IN, D, R_OUT, D)."""
    E = Js ** 2
    tot = E.sum()
    Md = E.sum((0, 2))
    T = E.sum((1, 3))
    ri, ro = np.meshgrid(np.arange(T.shape[0]), np.arange(T.shape[1]), indexing="ij")
    M = Js.reshape(Js.shape[0] * Js.shape[1], -1)
    sv = np.linalg.svd(M, compute_uv=False)
    return dict(dim_diag=float(np.trace(Md) / tot), same_row=float(T[ri == ro].sum() / tot),
                near2=float(T[np.abs(ri - ro) <= 2].sum() / tot), far5=float(T[ro >= ri + 5].sum() / tot),
                gain=float(np.sqrt(tot)), nonlin=float(np.linalg.norm(Jb - Js) / np.sqrt(tot)),
                eff_rank=float(sv.sum() ** 2 / (sv ** 2).sum()))


# ------------------------------------------------------------------ loaders
def load_droid(root, name, calib, frames):
    a = np.load(Path(root) / f"{name}.npz")
    scale = np.asarray(calib["jv_scale"])
    tool = calib["fk_tool"]
    AE, Z = a["act_env"], a["z"].astype(np.float32)
    q0 = frames["joint"]
    out = []
    for i in range(len(AE)):
        v = np.clip(AE[i, :K_CMP, :H_EXEC, :7], -1, 1)
        q = q0[i][None, None] + np.cumsum(v * scale, axis=1)
        D = (fk(q[:, -1], tool) - fk(q0[i], tool)[None]) * 100
        g = np.where(AE[i, :K_CMP, :H_EXEC, 7].mean(1) > 0.5, 1, -1)
        out.append((D, g, Z[i, :K_CMP, :10, :8].reshape(K_CMP, -1)))
    J = [(a["J"][j, 0].reshape(10, 8, 10, 8), a["J"][j, 1].reshape(10, 8, 10, 8)) for j in range(len(a["J"]))]
    # data check: logged 8-step displacement vs pi0's mean displacement
    logged = (frames["logged_cart"][:, -1] - frames["logged_cart"][:, 0]) * 100
    return out, J, logged


def load_libero(root, probe):
    from rid.mapper import NoiseMapper, calibrate
    mapper = NoiseMapper(calibrate(probe), 50, 32)
    out, J = [], []
    for f in sorted(glob.glob(f"{root}/*/*_ep*.npz")):
        a = np.load(f)
        A, Z = a["actions"], a["z"].astype(np.float32)
        for i in range(len(A)):
            D = np.array([[mapper.predicted_motion(A[i, k, :H_EXEC])[ax] for ax in ("x", "y", "z")] for k in range(K_CMP)])
            g = np.where(A[i, :K_CMP, :H_EXEC, 6].mean(1) > 0, 1, -1)
            out.append((D, g, Z[i, :K_CMP, :10, :7].reshape(K_CMP, -1)))
            Js = a["J_small"][i].astype(np.float32).reshape(10, 7, 16, 7)[:, :, :10]
            Jb = a["J_big"][i].astype(np.float32).reshape(10, 7, 16, 7)[:, :, :10]
            J.append((Js, Jb))
    return out, J


# ------------------------------------------------------------------ report
def summarize(rows, jacs):
    med = lambda v: float(np.median(v)) if len(v) else float("nan")
    s = dict(n=len(rows), pc1=med([r["pc1"] for r in rows]), pc1_p90=float(np.percentile([r["pc1"] for r in rows], 90)),
             motion=med([r["motion"] for r in rows]), rel=med([r["rel"] for r in rows if r["rel"] is not None]),
             gsplit=float(np.mean([r["gmin"] >= 0.2 for r in rows])),
             choice=float(np.mean([r["choice"] for r in rows])), choice_sf=float(np.mean([r["choice_sf"] for r in rows])),
             choice_motion=float(np.mean([r["choice"] and r["kind"] == "motion" for r in rows])))
    seps = [(r["sep"], r["maj"]) for r in rows if r["sep"] is not None]
    s["sep_n"] = len(seps)
    s["sep_acc"] = med([x[0] for x in seps])
    s["sep_maj"] = med([x[1] for x in seps])
    jm = [jac_metrics(a, b) for a, b in jacs]
    for k in ("dim_diag", "same_row", "near2", "far5", "gain", "nonlin", "eff_rank"):
        s["jac_" + k] = med([m[k] for m in jm])
    s["jac_n"] = len(jm)
    return s, jm


def figure(out, res, per_state, examples):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C = {"pi0-LIBERO": "#257de0", "pi0-DROID": "#f47230", "pi0.5-DROID": "#00b894"}
    INK, INK2 = "#191919", "#666666"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    names = [n for n in C if n in res]
    fig, ax = plt.subplots(2, 3, figsize=(13.5, 7.6))
    ax = ax.ravel()

    def style(a, title):
        a.set_title(title, loc="left", fontsize=9.5, color=INK)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.grid(axis="y", color="#eeeeee")
        a.set_axisbelow(True)

    def bars(a, key, title, ylabel, pct=True, extra=None):
        x = np.arange(len(names))
        v = [res[n][key] for n in names]
        a.bar(x, v, 0.6, color=[C[n] for n in names], zorder=3)
        for xi, vi in zip(x, v):
            a.text(xi, vi, f"{vi:.0%}" if pct else f"{vi:.2f}", ha="center", va="bottom", fontsize=8.5, color=INK)
        if extra:
            for xi, n in zip(x, names):
                a.plot([xi - 0.3, xi + 0.3], [res[n][extra]] * 2, color=INK, lw=1.5, ls="--", zorder=4)
        a.set_xticks(x, names)
        a.set_ylabel(ylabel)
        style(a, title)

    # (a) spread distribution
    a = ax[0]
    for n in names:
        v = np.sort([r["pc1"] for r in per_state[n]])
        a.plot(v, np.linspace(0, 1, len(v)), color=C[n], lw=2, label=f"{n} (median {np.median(v):.2f})")
    a.set_xscale("log")
    a.set_xlabel("PC1 sd of the 32 samples' 8-step hand displacement (cm, log)")
    a.set_ylabel("share of states ≤ x")
    a.legend(frameon=False, fontsize=8, loc="lower right")
    style(a, "(a) Spread across noise samples, per state")
    # (b) relative spread
    a = ax[1]
    for n in names:
        v = np.sort([r["rel"] for r in per_state[n] if r["rel"] is not None])
        a.plot(v, np.linspace(0, 1, len(v)), color=C[n], lw=2, label=f"{n} (median {np.median(v):.2f})")
    a.set_xscale("log")
    a.set_xlabel("PC1 sd / |mean motion| (scale-free; states moving > 1 cm)")
    a.set_ylabel("share of states ≤ x")
    a.legend(frameon=False, fontsize=8, loc="lower right")
    style(a, "(b) Spread relative to the motion itself")
    # (c) real choice share
    bars(ax[2], "choice", "(c) States with a real choice between modes\n(minority ≥ 20 %, ≥ 2 cm apart or other gripper)",
         "share of states")
    # (d) separability
    a = ax[3]
    x = np.arange(len(names))
    v = [res[n]["sep_acc"] for n in names]
    a.bar(x, v, 0.6, color=[C[n] for n in names], zorder=3)
    for xi, n in zip(x, names):
        a.plot([xi - 0.3, xi + 0.3], [res[n]["sep_maj"]] * 2, color=INK, lw=1.5, ls="--", zorder=4)
        a.text(xi, res[n]["sep_acc"], f"{res[n]['sep_acc']:.0%}\n(n={res[n]['sep_n']})", ha="center", va="bottom",
               fontsize=8, color=INK)
    a.set_xticks(x, names)
    a.set_ylim(0, 1.15)
    a.set_ylabel("held-out accuracy (median)")
    style(a, "(d) Can the noise tell which mode? (real-choice states)\nbars: noise → mode classifier; dashed: majority guess")
    # (e) jacobian
    a = ax[4]
    keys = (("jac_dim_diag", "same dim"), ("jac_near2", "within ±2 steps"), ("jac_far5", "≥ 5 steps later"))
    w = 0.25
    for j, n in enumerate(names):
        vals = [res[n][k] for k, _ in keys]
        a.bar(np.arange(len(keys)) + (j - 1) * w, vals, w * 0.92, color=C[n], label=n, zorder=3)
    a.set_xticks(np.arange(len(keys)), [lab for _, lab in keys])
    a.set_ylabel("share of noise → action response")
    a.legend(frameon=False, fontsize=8)
    style(a, "(e) Noise→action Jacobian (1 = like an action residual)")
    # (f) examples
    a = ax[5]
    for n, (D, lab) in examples.items():
        if D is None:
            continue
        c = D - D.mean(0)
        u = np.linalg.svd(c, full_matrices=False)[2][:2]
        P = c @ u.T
        a.scatter(P[:, 0], P[:, 1], s=22, color=C[n], alpha=0.85, edgecolor="white", linewidth=0.6, label=n)
    a.set_xlabel("PC1 (cm)")
    a.set_ylabel("PC2 (cm)")
    a.set_aspect("equal", adjustable="datalim")
    a.legend(frameon=False, fontsize=8)
    style(a, "(f) 32 samples at the median-spread state\n(centred, same cm scale)")
    fig.text(0.01, 0.005, "Open loop on logged frames: DROID = droid_100 (184 states from 46 episodes, training distribution); "
             "LIBERO = jacobian states on unseen libero_90 tasks. 8 steps = 0.53 s (DROID, 15 Hz) vs 0.4 s (LIBERO, 20 Hz).",
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, dpi=140)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--libero", required=True)
    p.add_argument("--probe", required=True)
    a = p.parse_args()
    root = Path(a.root)
    rep = root / "report"
    rep.mkdir(exist_ok=True)
    calib = json.load(open(root / "calib.json"))
    frames = np.load(root / "frames.npz")
    rng = np.random.default_rng(0)
    data, extra = {}, {}
    for cfg, name in (("pi0_droid", "pi0-DROID"), ("pi05_droid", "pi0.5-DROID")):
        if (root / f"{cfg}.npz").exists():
            rows, J, logged = load_droid(root, cfg, calib, frames)
            data[name] = (rows, J)
            mean_d = np.stack([r[0].mean(0) for r in rows])
            ok = np.linalg.norm(logged, axis=1) > 1.0
            cosv = (mean_d[ok] * logged[ok]).sum(1) / (np.linalg.norm(mean_d[ok], axis=1) * np.linalg.norm(logged[ok], axis=1))
            extra[name] = dict(logged_cos_median=float(np.median(cosv)), logged_n=int(ok.sum()),
                               sanity=json.load(open(root / f"{cfg}_sanity.json")))
    data["pi0-LIBERO"] = load_libero(a.libero, a.probe)
    res, per_state, examples = {}, {}, {}
    for name, (rows, J) in data.items():
        ms = [state_metrics(D, g, Zf, rng) for D, g, Zf in rows]
        per_state[name] = ms
        res[name], _ = summarize(ms, J)
        res[name].update(extra.get(name, {}))
        i = int(np.argsort([m["pc1"] for m in ms])[len(ms) // 2])
        examples[name] = (rows[i][0], None)
    order = [n for n in ("pi0-LIBERO", "pi0-DROID", "pi0.5-DROID") if n in res]
    md = ["# noise_diversity: noise diversity of pi0-LIBERO vs pi0-DROID vs pi0.5-DROID (open loop, same metrics)", "",
          f"K = {K_CMP} noises per state, first {H_EXEC} steps; hand displacement in cm (DROID via Panda FK from joint "
          f"velocities, FK error {calib['fk_mean_err_cm']:.3f} cm; LIBERO via the vlm_planner mapper).", "",
          "| metric | " + " | ".join(order) + " |", "|---|" + "---:|" * len(order)]
    rowsdef = [("states", "n", "{:.0f}"), ("median |mean motion| cm", "motion", "{:.2f}"),
               ("median PC1 sd cm", "pc1", "{:.2f}"), ("p90 PC1 sd cm", "pc1_p90", "{:.2f}"),
               ("median PC1 sd / motion", "rel", "{:.2f}"), ("states with gripper split >= 20 %", "gsplit", "{:.0%}"),
               ("real choice (primitives def.)", "choice", "{:.0%}"), ("  of which motion modes (not gripper)", "choice_motion", "{:.0%}"),
               ("bimodal along PC1 beyond Gaussian p99 (scale-free) or gripper split", "choice_sf", "{:.0%}"),
               ("choice states scored for separability", "sep_n", "{:.0f}"),
               ("noise -> mode accuracy (median)", "sep_acc", "{:.0%}"), ("majority guess (median)", "sep_maj", "{:.0%}"),
               ("Jacobian states", "jac_n", "{:.0f}"), ("Jacobian same-dim share", "jac_dim_diag", "{:.2f}"),
               ("Jacobian within +-2 steps", "jac_near2", "{:.2f}"), ("Jacobian >= 5 steps later", "jac_far5", "{:.2f}"),
               ("Jacobian gain |J|", "jac_gain", "{:.2f}"), ("Jacobian non-linearity", "jac_nonlin", "{:.2f}"),
               ("Jacobian effective rank", "jac_eff_rank", "{:.1f}")]
    for label, key, fmt in rowsdef:
        md.append(f"| {label} | " + " | ".join(fmt.format(res[n][key]) for n in order) + " |")
    md += ["", "Sanity (DROID): " + "; ".join(
        f"{n}: deterministic decode max diff {extra[n]['sanity']['det_max']:.2g}, cos(first action, logged joint "
        f"velocity) {extra[n]['sanity']['first_action_cos_median']:+.2f}, cos(mean 8-step displacement, logged) "
        f"{extra[n]['logged_cos_median']:+.2f} (n={extra[n]['logged_n']})" for n in extra), "",
           "Jacobian: LIBERO dims = end-effector x y z rx ry rz gripper (7); DROID dims = 7 joint velocities + gripper (8). "
           "Rows 0-9 in and out for all."]
    (rep / "summary.md").write_text("\n".join(md) + "\n")
    json.dump(res, open(rep / "summary.json", "w"), indent=2)
    figure(rep / "fig_diversity.png", res, per_state, examples)
    print("\n".join(md))


if __name__ == "__main__":
    main()
