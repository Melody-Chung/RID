"""direction_templates, single state: where do the inverted direction noises sit relative to the Gaussian prior,
and what does a plain N(0, I) sample make the robot do?

Input: single_state.npz from single_state.py. Per probed state:
  PCA      fit on dz = z_dir,alpha - z_none (12 directions x alphas, action dims 0-6), in two views:
           flat (H x 7 values) and mean (7 values: mean over the chunk). Everything is drawn relative
           to z_none, so each direction is a ray out of the origin and alpha moves along it.
  prior    z ~ N(0, I) projected on the same axes: centred at proj(0 - z_none), covariance
           P P^T * s (s = 1 flat, 1/H mean), so the 1 sigma / 2 sigma boundaries are circles of radius
           sqrt(s) and 2 sqrt(s). The sampled z_i and pi0's own z_base are drawn on top.
  sigma    distance of each edit from the prior along its own direction, in sigma units
           (||f(dz)|| / sqrt(s)), and the alpha at which it reaches 1 sigma and 2 sigma.
  behaviour each Gaussian sample was decoded and executed for K steps from the same snapshot as the
           edits; its hand motion (translation + rotation) relative to pi0's own branch (z_base) is
           labelled with the closest of the 12 measured edit motions (cosine, after scaling translation
           and rotation to the edits' typical size), with an equivalent alpha (projection on that
           edit's motion per unit alpha). Motion below 10% of the edit size is labelled "~none".
NumPy + Matplotlib.
"""

import argparse
import json
from pathlib import Path

import numpy as np

ENV_DIM = 7
NONE_LABEL = "~none"
# Composite encoding (dataviz skill: at most 3 hues in a scatter): hue = axis within its group,
# marker = group (circle translation, triangle rotation), filled = "+", hollow = "-".
HUES = ("#257de0", "#f47230", "#00b894")
INK, INK_2, PRIOR = "#1f1f1f", "#6b6b6b", "#9c9c9c"


def load(path):
    with np.load(path, allow_pickle=False) as a:
        data = {k: a[k] for k in a.files if k != "meta_json"}
        meta = json.loads(str(a["meta_json"]))
    return data, meta


def style(direction):
    axis = direction[1:]
    rotation = axis.startswith("r")
    hue = HUES["xyz".index(axis[-1])]
    return dict(color=hue, marker="^" if rotation else "o", filled=direction[0] == "+")


# ----------------------------------------------------------------------------- noise space
def view(z, name):
    """(..., H, D) -> (..., n) features on action dims 0-6, and the prior variance per feature."""
    z = np.asarray(z, np.float64)[..., :ENV_DIM]
    if name == "flat":
        return z.reshape(*z.shape[:-2], -1), 1.0
    if name == "mean":
        return z.mean(axis=-2), 1.0 / z.shape[-2]
    raise ValueError(name)


def fit_pca(X, k=3):
    """Principal axes (k, n) and explained-variance ratios of the rows of X (centred)."""
    Xc = X - X.mean(axis=0)
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    ev = S ** 2 / max(float(np.sum(S ** 2)), 1e-12)
    return Vt[:k], ev[:k]


def sigma_distance(dz_view, var):
    """Distance of each edit from z_none in prior-sigma units along its own direction."""
    return np.linalg.norm(dz_view, axis=-1) / np.sqrt(var)


def alpha_at(alphas, dist, level):
    """Smallest measured-range alpha where the sigma distance reaches `level`, by linear interpolation
    between measured alphas. None if never reached; "floor" if already reached at the smallest alpha
    (inverting even a tiny edit moves the noise that far, so no alpha in the range is closer)."""
    a, d = np.asarray(alphas, float), np.asarray(dist, float)
    if d[0] >= level:
        return "floor"
    for i in range(1, len(a)):
        if d[i] >= level:
            return float(a[i - 1] + (level - d[i - 1]) * (a[i] - a[i - 1]) / max(d[i] - d[i - 1], 1e-12))
    return None


# ----------------------------------------------------------------------------- behaviour
def motion6(disp, rot):
    return np.concatenate([np.asarray(disp, float), np.asarray(rot, float)], axis=-1)


def calibrate(edit_motion, directions, ref_index):
    """Edit motion at the reference alpha, (D, 6), and a per-component scale that puts translation (m)
    and rotation (rad) on the size of a typical edit."""
    C = np.asarray(edit_motion, float)[:, ref_index]
    trans = [np.linalg.norm(C[i, :3]) for i, d in enumerate(directions) if not d[1:].startswith("r")]
    rot = [np.linalg.norm(C[i, 3:]) for i, d in enumerate(directions) if d[1:].startswith("r")]
    st = float(np.median(trans)) if trans else 1.0
    sr = float(np.median(rot)) if rot else 1.0
    return C, np.array([st] * 3 + [sr] * 3)


def classify(motion, C, scale, directions, ref_alpha, floor=0.1):
    """Label each motion (N, 6) with the closest edit motion. Returns labels, cosine, equivalent alpha
    (projection on the labelled edit's motion, in alpha units) and the scaled magnitude."""
    m = np.asarray(motion, float) / scale
    c = C / scale
    cn = c / np.linalg.norm(c, axis=1, keepdims=True)
    norm = np.linalg.norm(m, axis=1)
    cos = (m @ cn.T) / np.maximum(norm[:, None], 1e-12)
    best = np.argmax(cos, axis=1)
    eq = ref_alpha * np.sum(m * c[best], axis=1) / np.sum(c[best] ** 2, axis=1)
    typical = float(np.median(np.linalg.norm(c, axis=1)))
    labels = np.array([directions[b] if n >= floor * typical else NONE_LABEL for b, n in zip(best, norm)])
    return labels, cos[np.arange(len(m)), best], eq, norm / typical


def action_labels(actions, base_env, directions, k):
    """No-simulator check: closest of the 12 unit action directions to the mean executed-row action change."""
    from rid.directions import action_vector
    V = np.stack([action_vector(d)[:6] for d in directions]).astype(float)
    delta = (np.asarray(actions)[:, :k, :6] - np.asarray(base_env)[None, :k, :6]).mean(axis=1)
    cos = delta @ V.T / np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-12)
    return np.array(directions)[np.argmax(cos, axis=1)]


def noise_cos(z_samples, z_base, dz_dirs):
    """|cos| between each sample's offset from z_base and each direction's dz (action dims, flat)."""
    a = (np.asarray(z_samples, float) - np.asarray(z_base, float))[..., :ENV_DIM].reshape(len(z_samples), -1)
    b = np.asarray(dz_dirs, float)[..., :ENV_DIM].reshape(len(dz_dirs), -1)
    return (a @ b.T) / np.maximum(np.linalg.norm(a, axis=1)[:, None] * np.linalg.norm(b, axis=1)[None], 1e-12)


# ----------------------------------------------------------------------------- one state
def analyze_state(data, meta, s):
    directions, alphas = meta["directions"], np.asarray(meta["alphas"], float)
    ref_alpha = float(meta["ref_alpha"])
    ref_index = int(np.argmin(np.abs(alphas - ref_alpha)))
    z_none, z_base = data["s_z_none"][s], data["s_z_base"][s]
    e_z = data["e_z"][s]                                         # (D, A, H, Dint)
    dz = e_z - z_none
    views = {}
    for name in ("flat", "mean"):
        X, var = view(dz, name)                                  # (D, A, n)
        P, ev = fit_pca(X.reshape(-1, X.shape[-1]))
        proj = lambda z: view(np.asarray(z) - z_none, name)[0] @ P.T
        dist = sigma_distance(X, var)                            # (D, A)
        views[name] = dict(P=P, ev=ev, var=var, edits=X @ P.T, prior_center=proj(np.zeros_like(z_none)),
                           z_base=proj(z_base), samples=proj(data["g_z"][s]), dist=dist,
                           in_plane=float(np.mean(np.sum((view(data["g_z"][s] - z_none, name)[0] @ P[:2].T) ** 2, 1)
                                                  / np.sum(view(data["g_z"][s] - z_none, name)[0] ** 2, 1))),
                           alpha_1=[alpha_at(alphas, dist[i], 1) for i in range(len(directions))],
                           alpha_2=[alpha_at(alphas, dist[i], 2) for i in range(len(directions))])
    edit_motion = motion6(data["e_disp"][s], data["e_rot"][s])   # (D, A, 6)
    C, scale = calibrate(edit_motion, directions, ref_index)
    g_motion = motion6(data["g_disp"][s], data["g_rot"][s])
    labels, cos, eq, mag = classify(g_motion, C, scale, directions, ref_alpha)
    centred = g_motion - g_motion.mean(axis=0)
    labels_mean, _, eq_mean, _ = classify(centred, C, scale, directions, ref_alpha)
    act = action_labels(data["g_actions"][s], data["s_base_env"][s], directions, int(meta["exec_steps"]))
    ncos = noise_cos(data["g_z"][s], z_base, dz[:, ref_index])
    nearest = np.array(directions)[np.argmax(ncos, axis=1)]
    hit = []   # dominant axis of the touched group (translation or rotation) has the asked sign
    for i, d in enumerate(directions):
        j = ["x", "y", "z", "rx", "ry", "rz"].index(d[1:])
        group = edit_motion[i][:, (j // 3) * 3:(j // 3) * 3 + 3]
        sign = 1.0 if d[0] == "+" else -1.0
        hit.append([float(np.argmax(np.abs(g)) == j % 3 and np.sign(g[j % 3]) == sign) for g in group])
    return dict(t=int(data["s_t"][s]), views=views, edit_motion=edit_motion, C=C, scale=scale,
                g_motion=g_motion, labels=labels, cos=cos, eq=eq, mag=mag,
                labels_mean=labels_mean, eq_mean=eq_mean, action_labels=act, noise_cos=ncos,
                noise_nearest=nearest, hit=np.asarray(hit), grip=data["g_grip"][s],
                recon=data["e_recon"][s])


# ----------------------------------------------------------------------------- plots
def _edit_rays(ax, pts, directions, alphas, three_d=False):
    for i, d in enumerate(directions):
        st = style(d)
        path = np.vstack([np.zeros((1, pts.shape[-1])), pts[i]])
        ax.plot(*path.T[: 3 if three_d else 2], color=st["color"], lw=1.2, alpha=.8)
        sizes = 14 + 46 * (alphas / alphas.max())
        face = st["color"] if st["filled"] else "white"
        ax.scatter(*pts[i].T[: 3 if three_d else 2], s=sizes, marker=st["marker"], facecolors=face,
                   edgecolors=st["color"], linewidths=1.2, zorder=3)
        tip = pts[i, -1]
        label = ax.text(*tip[: 3 if three_d else 2], f" {d}", fontsize=8, color=INK)
        if not three_d:
            label.set_clip_on(True)


def _prior(ax, v, k_sigma=(1, 2), three_d=False):
    c, r = v["prior_center"], np.sqrt(v["var"])
    if three_d:
        u, w = np.mgrid[0:2 * np.pi:24j, 0:np.pi:12j]
        for k, ls in zip(k_sigma, ("-", "--")):
            ax.plot_wireframe(c[0] + k * r * np.cos(u) * np.sin(w), c[1] + k * r * np.sin(u) * np.sin(w),
                              c[2] + k * r * np.cos(w), color=INK_2, lw=.4, alpha=.5)
        return
    th = np.linspace(0, 2 * np.pi, 200)
    for k, ls in zip(k_sigma, ("-", "--")):
        ax.plot(c[0] + k * r * np.cos(th), c[1] + k * r * np.sin(th), ls, color=INK, lw=1.2,
                label=f"prior N(0,I): {k}σ")


def plot_pca(st, directions, alphas, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(13, 11.5))
    for row, name in enumerate(("flat", "mean")):
        v = st["views"][name]
        for col, zoom in enumerate((False, True)):
            ax = axes[row, col]
            ax.scatter(*v["samples"][:, :2].T, s=9, color=PRIOR, alpha=.6, lw=0, label="Gaussian samples z_i")
            _prior(ax, v)
            _edit_rays(ax, v["edits"][..., :2], directions, alphas)
            ax.scatter(0, 0, marker="x", s=70, color=INK, zorder=4, label="z_none (inverted base chunk)")
            ax.scatter(*v["z_base"][:2], marker="*", s=160, color=INK, edgecolors="white", zorder=5,
                       label="z_base (pi0's own noise)")
            ax.axhline(0, color="#e6e6e6", lw=.6, zorder=0)
            ax.axvline(0, color="#e6e6e6", lw=.6, zorder=0)
            if zoom:
                c, r = v["prior_center"], 3.2 * np.sqrt(v["var"])
                ax.set_xlim(c[0] - r, c[0] + r)
                ax.set_ylim(c[1] - r, c[1] + r)
            ax.set_aspect("equal", adjustable="datalim" if not zoom else "box")
            ax.set_xlabel(f"PC1 ({v['ev'][0]:.0%})")
            ax.set_ylabel(f"PC2 ({v['ev'][1]:.0%})")
            ax.set_title(f"{name} view ({'H×7' if name == 'flat' else 'chunk mean, 7'} values)"
                         + (": zoom on the prior, ±3.2σ" if zoom else ""), fontsize=10)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=9, frameon=False)
    fig.suptitle(f"t={st['t']}: inverted direction noises (rays: alpha {', '.join(f'{a:g}' for a in alphas)}; "
                 "filled +, hollow −; ○ translation, △ rotation) vs the Gaussian prior", fontsize=11)
    fig.tight_layout(rect=(0, .04, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_pca3d(st, directions, alphas, path):
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(15, 7))
    for j, name in enumerate(("flat", "mean")):
        v = st["views"][name]
        ax = fig.add_subplot(1, 2, j + 1, projection="3d")
        ax.scatter(*v["samples"][:, :3].T, s=5, color=PRIOR, alpha=.5)
        _prior(ax, v, three_d=True)
        _edit_rays(ax, v["edits"], directions, alphas, three_d=True)
        ax.scatter(0, 0, 0, marker="x", s=60, color=INK)
        ax.scatter(*v["z_base"][:3], marker="*", s=140, color=INK)
        ax.set_xlabel(f"PC1 ({v['ev'][0]:.0%})")
        ax.set_ylabel(f"PC2 ({v['ev'][1]:.0%})")
        ax.set_zlabel(f"PC3 ({v['ev'][2]:.0%})")
        ax.set_title(f"{name} view; grey wireframes = 1σ and 2σ spheres of N(0, I)", fontsize=10)
    fig.suptitle(f"t={st['t']}: PCA 3-D (x = z_none, ★ = z_base, grey dots = Gaussian samples)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _ellipse(ax, X, ls, label):
    cov = np.cov(X.T)
    vals, vecs = np.linalg.eigh(cov)
    th = np.linspace(0, 2 * np.pi, 200)
    circle = np.stack([np.cos(th), np.sin(th)])
    for k, style_ in zip((1, 2), ("-", "--")):
        pts = X.mean(0)[:, None] + vecs @ (k * np.sqrt(np.maximum(vals, 0))[:, None] * circle)
        ax.plot(*pts, style_, color=INK, lw=1.1, label=f"{label} {k}σ" if ls else None)


def plot_behaviour(st, directions, alphas, path):
    import matplotlib.pyplot as plt
    pairs = [((0, 1), "x", "y"), ((0, 2), "x", "z"), ((1, 2), "y", "z"),
             ((3, 4), "rx", "ry"), ((3, 5), "rx", "rz"), ((4, 5), "ry", "rz")]
    fig, axes = plt.subplots(2, 3, figsize=(16, 10.5))
    for ax, ((i, j), a, b) in zip(axes.ravel(), pairs):
        unit, name = (100.0, "cm") if i < 3 else (180 / np.pi, "deg")
        g = st["g_motion"][:, [i, j]] * unit
        ax.scatter(*g.T, s=9, color=PRIOR, alpha=.7, lw=0, label="Gaussian samples (vs z_base branch)")
        _ellipse(ax, g, True, "samples")
        group = [d for d in directions if d[1:].startswith("r") == (i >= 3)]
        for d in group:
            k = directions.index(d)
            pts = st["edit_motion"][k][:, [i, j]] * unit
            s_ = style(d)
            ax.plot(*np.vstack([[0, 0], pts]).T, color=s_["color"], lw=1.2)
            ax.scatter(*pts.T, s=14 + 46 * alphas / alphas.max(), marker=s_["marker"],
                       facecolors=s_["color"] if s_["filled"] else "white", edgecolors=s_["color"], zorder=3)
            ax.text(*pts[-1], f" {d}", fontsize=8, color=INK, clip_on=True)
        ax.scatter(0, 0, marker="*", s=120, color=INK, zorder=4, label="pi0's own branch (z_base)")
        ax.set_xlabel(f"{a} [{name}]")
        ax.set_ylabel(f"{b} [{name}]")
        ax.set_aspect("equal", adjustable="datalim")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.suptitle(f"t={st['t']}: hand motion after {st.get('k', '')} steps relative to pi0's own branch. Rays = inverted "
                 "direction edits (alpha grows outward); ellipses = 1σ / 2σ of the Gaussian samples", fontsize=11)
    fig.tight_layout(rect=(0, .04, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_labels(states, directions, path):
    import matplotlib.pyplot as plt
    cats = list(directions) + [NONE_LABEL]
    fig, axes = plt.subplots(1, len(states), figsize=(6.5 * len(states), 5), squeeze=False)
    for ax, st in zip(axes[0], states):
        share = np.array([np.mean(st["labels"] == c) for c in cats]) * 100
        y = np.arange(len(cats))[::-1]
        ax.barh(y, share, color=HUES[0], height=.7)
        ax.set_yticks(y, cats)
        for yy, v in zip(y, share):
            if v > 0:
                ax.text(v + .5, yy, f"{v:.0f}%", va="center", fontsize=8, color=INK)
        ax.set_xlabel("share of Gaussian samples [%]")
        ax.set_title(f"t={st['t']}: closest edit to each sample's executed motion", fontsize=10)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="x", color="#ececec", lw=.6)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------- report
def analyze(path, out=None, plots=True):
    data, meta = load(path)
    out = Path(out) if out else Path(path).parent / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    directions, alphas = meta["directions"], np.asarray(meta["alphas"], float)
    k = int(meta["exec_steps"])
    states = []
    for s in range(len(data["s_t"])):
        st = analyze_state(data, meta, s)
        st["k"] = k
        states.append(st)
    pct = lambda v, q: float(np.percentile(v, q))
    md = ["# direction_templates, single state: inverted direction noise vs the Gaussian prior", "",
          f"- Model: **pi0-LIBERO** (OpenPI `pi0_libero`, frozen; flow matching, H={meta['H']}, "
          f"{meta['args']['num_steps']} Euler steps), robot Franka Panda (OSC delta control)",
          f"- Task: `{meta['suite']}` {meta['task_id']}, `{meta['task']}` (\"{meta['prompt']}\"); "
          f"episode seed {meta['episode_seed']} (LIBERO init state {meta['episode_seed']} mod 50)",
          f"- Inversion: {meta['method']} (action → noise), offset edits a_d += alpha on every chunk row; "
          f"alphas {', '.join(f'{a:g}' for a in alphas)}; each branch executes K={k} steps from the same snapshot",
          f"- Gaussian samples: {meta['samples']} draws of z ~ N(0, I) per state, decoded by pi0 and executed for K steps",
          "- Same states and noise as `elements/probe` (states 000 and 003 at t=0 and t=30): z_base agrees with the "
          f"direction_templates probe to {meta.get('probe_check', 'n/a')}.", ""]
    report = dict(npz=str(path), meta={k_: meta[k_] for k_ in ("task", "prompt", "method", "alphas", "directions")},
                  states=[])
    for st in states:
        t = st["t"]
        md += [f"## State t={t}", "",
               f"![](02_pca2d_t{t:03d}.png)", "",
               "### Noise space", "",
               "Each edit's distance from z_none along its own direction, in units of the prior's std on that "
               "direction (N(0, I) has std 1 along any unit vector of the flat view, 1/√H in the mean view).", "",
               "| Direction | hit (alphas) | σ at " + " | σ at ".join(f"{a:g}" for a in alphas)
               + " | alpha at 1σ | alpha at 2σ |",
               "|---|---|" + "---:|" * len(alphas) + "---:|---:|"]
        v = st["views"]["flat"]
        for i, d in enumerate(directions):
            f = lambda x: "not reached" if x is None else (f"< {alphas[0]:g}" if x == "floor" else f"{x:.3f}")
            md.append(f"| {d} | {int(st['hit'][i].sum())}/{len(alphas)} | "
                      + " | ".join(f"{x:.1f}" for x in v["dist"][i]) + f" | {f(v['alpha_1'][i])} | {f(v['alpha_2'][i])} |")
        floor = float(np.median(v["dist"][:, 0]))
        md += ["",
               f"- **Inversion floor:** at the smallest alpha ({alphas[0]:g}) the edits already sit {floor:.1f}σ "
               f"(median) from z_none, and σ barely grows until alpha ≈ 0.05-0.1. Inverting a near-zero edit does "
               f"not return a noise near z_none (the inversion is not unique, flow_inversion 1b), so no alpha in this range "
               f"lands inside the 1σ or 2σ boundary.",
               f"- PCA explained variance (flat): {', '.join(f'{e:.1%}' for e in v['ev'])}; "
               f"(mean view): {', '.join(f'{e:.1%}' for e in st['views']['mean']['ev'])}.",
               f"- A Gaussian sample puts only {v['in_plane']:.2%} of its (flat) energy in the PC1–PC2 plane, "
               f"so its spread there is the 1σ circle, while the alpha={alphas[-1]:g} edits sit "
               f"{np.median(v['dist'][:, -1]):.0f}σ out (median).",
               f"- |cos| between a sample's offset (z_i − z_base) and any direction's dz (alpha {meta['ref_alpha']:g}): "
               f"median {np.median(np.abs(st['noise_cos'])):.3f}, max over samples×directions "
               f"{np.abs(st['noise_cos']).max():.3f} (random vectors in {v['P'].shape[1]} dims: ~{1 / np.sqrt(v['P'].shape[1]):.3f}).",
               "", "### What a Gaussian sample makes the robot do", "",
               f"![](04_behaviour_t{t:03d}.png)", "",
               "Label = closest of the 12 measured edit motions (cosine; translation and rotation scaled to the "
               "edits' typical size). Equivalent alpha = the sample's motion projected on that edit's motion, "
               f"in alpha units. Reference = pi0's own branch from z_base. `{NONE_LABEL}` = motion < 10% of a typical edit.", "",
               "| Label | share | mean cos | equivalent alpha (median, 90th pct) | agrees with action-only label | "
               "agrees with nearest noise direction |", "|---|---:|---:|---|---:|---:|"]
        rows = []
        for c in list(directions) + [NONE_LABEL]:
            m = st["labels"] == c
            if not m.any():
                continue
            rows.append(dict(label=c, share=float(m.mean()), cos=float(st["cos"][m].mean()),
                             eq_median=float(np.median(st["eq"][m])), eq_p90=pct(st["eq"][m], 90),
                             act_agree=float(np.mean(st["action_labels"][m] == c)),
                             noise_agree=float(np.mean(st["noise_nearest"][m] == c))))
        for r in sorted(rows, key=lambda r: -r["share"]):
            md.append(f"| {r['label']} | {r['share']:.0%} | {r['cos']:.2f} | {r['eq_median']:.3f}, {r['eq_p90']:.3f} | "
                      f"{r['act_agree']:.0%} | {r['noise_agree']:.0%} |")
        trans_cm = np.linalg.norm(st["g_motion"][:, :3], axis=1) * 100
        rot_deg = np.linalg.norm(st["g_motion"][:, 3:], axis=1) * 180 / np.pi
        ref_i = int(np.argmin(np.abs(alphas - float(meta["ref_alpha"]))))
        edit_cm = np.median([np.linalg.norm(st["edit_motion"][i, ref_i, :3]) for i, d in enumerate(directions)
                             if not d[1:].startswith("r")]) * 100
        edit_deg = np.median([np.linalg.norm(st["edit_motion"][i, ref_i, 3:]) for i, d in enumerate(directions)
                              if d[1:].startswith("r")]) * 180 / np.pi
        share_mean = {c: float(np.mean(st["labels_mean"] == c)) for c in set(st["labels_mean"].tolist())}
        top_mean = sorted(share_mean.items(), key=lambda kv: -kv[1])[:4]
        md += ["",
               f"- Sample motion vs pi0's own branch after {k} steps: translation median {np.median(trans_cm):.2f} cm "
               f"(90th pct {pct(trans_cm, 90):.2f}), rotation median {np.median(rot_deg):.2f}° "
               f"(90th pct {pct(rot_deg, 90):.2f}). An alpha={meta['ref_alpha']:g} edit moves {edit_cm:.2f} cm / {edit_deg:.2f}°.",
               f"- Gripper: {np.mean(np.abs(st['grip']) > 1e-3):.0%} of samples change the gripper width by > 1 mm.",
               "- Relative to the samples' mean motion instead of z_base: top labels "
               + ", ".join(f"{c} {v_:.0%}" for c, v_ in top_mean) + ".", ""]
        report["states"].append(dict(t=t, labels=rows, alpha_1sigma=dict(zip(directions, v["alpha_1"])),
                                     alpha_2sigma=dict(zip(directions, v["alpha_2"])),
                                     sigma_distance={d: v["dist"][i].tolist() for i, d in enumerate(directions)},
                                     explained_variance=dict(flat=v["ev"].tolist(),
                                                             mean=st["views"]["mean"]["ev"].tolist()),
                                     hit={d: st["hit"][i].tolist() for i, d in enumerate(directions)},
                                     sample_translation_cm_median=float(np.median(trans_cm)),
                                     sample_rotation_deg_median=float(np.median(rot_deg))))
    md += ["## Figures and GIFs", "",
           "- `02_pca2d_t*.png`: PCA of dz (flat and mean views), full and zoomed on the prior; "
           "`03_pca3d_t*.png`: 3-D; `04_behaviour_t*.png`: executed hand motion; `05_labels.png`: label shares.",
           "- GIFs (in the run folder, one level up): `t*_inv_<dir>_a<alpha>.gif` = pi0's own branch | inverted edit, "
           "whole chunk executed; `t*_overview_translation.gif` / `_rotation.gif` = pi0 | six edits; "
           "`t*_gauss_<label>_s<i>.gif` = pi0 | the clearest Gaussian sample with that label; "
           "`t*_gauss_random.gif` = pi0 | five arbitrary samples."]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    (out / "single_state.json").write_text(json.dumps(report, indent=2, default=lambda x: None) + "\n")
    if plots:
        import matplotlib
        matplotlib.use("Agg")
        for st in states:
            plot_pca(st, directions, alphas, out / f"02_pca2d_t{st['t']:03d}.png")
            plot_pca3d(st, directions, alphas, out / f"03_pca3d_t{st['t']:03d}.png")
            plot_behaviour(st, directions, alphas, out / f"04_behaviour_t{st['t']:03d}.png")
        plot_labels(states, directions, out / "05_labels.png")
    print("\n".join(md))
    return report, states


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npz")
    parser.add_argument("--out", default=None)
    parser.add_argument("--no-plots", action="store_true")
    cli = parser.parse_args()
    analyze(cli.npz, cli.out, plots=not cli.no_plots)
