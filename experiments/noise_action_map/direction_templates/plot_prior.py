"""direction_templates PCA with the Gaussian prior drawn in: the inverted direction clusters (dz = z_dir - z_none,
all probe states pooled) next to plain N(0, I) samples on the same PCA axes.

dz = 0 is "no edit". The prior's samples are placed there as eps ~ N(0, I) (same H x 7 action dims of
the noise), projected with the same axes: they show how far a fresh Gaussian draw spreads compared with
the direction clusters. N(0, I) has std 1 along any unit direction of the flat view (H x 7 values) and
1/sqrt(H) in the mean view (7 values, mean over the chunk), so the 1 sigma / 2 sigma boundaries are
circles (spheres in 3-D) of those radii around the no-edit point. CPU only.
"""

import argparse
from pathlib import Path

import numpy as np

from rid import noise_analysis as na
from rid.directions import SEVEN_DOF

SELECTIONS = {"translation": ("+x", "-x", "+y", "-y", "+z", "-z"), "all": SEVEN_DOF}


def build(probe, method, selection, n_samples, seed):
    s, c, _, meta = na.load_probe(probe)
    method = method or na.inversion_editors(meta)[0]
    wanted = SELECTIONS[selection]
    deltas = {k: v for k, v in na.noise_deltas(c, method).items() if k[1] in wanted}
    keys = list(deltas)
    names = np.array([k[1] for k in keys])
    H = next(iter(deltas.values())).shape[0]
    eps = np.random.default_rng(seed).standard_normal((n_samples, H, 7))
    views = {}
    for name, feat, var in (("flat", lambda z: z[..., :7].reshape(len(z), -1), 1.0),
                            ("mean", lambda z: z[..., :7].mean(axis=1), 1.0 / H)):
        X = feat(np.stack([deltas[k] for k in keys]))
        scores, comps, ev, mean = na.pca(X, 3)
        views[name] = dict(scores=scores, ev=ev, var=var, origin=(np.zeros(X.shape[1]) - mean) @ comps.T,
                           samples=(feat(eps) - mean) @ comps.T)
    order = [d for d in SEVEN_DOF if d in set(names)]
    return dict(names=names, order=order, views=views, method=method, n_states=len(s["t"]), H=H)


def plot(data, out, selection):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap("tab20")
    color = {d: cmap(i % 20) for i, d in enumerate(SEVEN_DOF)}          # same colours as project_elements
    titles = dict(flat="flat view (H×7 values)", mean="mean view (7 values)")
    th = np.linspace(0, 2 * np.pi, 200)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, name in zip(axes, ("flat", "mean")):
        v = data["views"][name]
        for d in data["order"]:
            m = data["names"] == d
            ax.scatter(v["scores"][m, 0], v["scores"][m, 1], s=10, alpha=.6, color=color[d], label=d)
        ax.scatter(v["samples"][:, 0], v["samples"][:, 1], s=6, color="0.35", alpha=.5, zorder=0,
                   label="N(0, I) samples")
        r = np.sqrt(v["var"])
        for k, ls in ((1, "-"), (2, "--")):
            ax.plot(v["origin"][0] + k * r * np.cos(th), v["origin"][1] + k * r * np.sin(th), ls, color="black",
                    lw=1.3, label=f"N(0, I) {k}σ (radius {k * r:.2g})")
        ax.set(xlabel=f"PC1 ({v['ev'][0]:.0%})", ylabel=f"PC2 ({v['ev'][1]:.0%})", title=f"PCA, {titles[name]}")
        ax.set_aspect("equal", adjustable="datalim")
    axes[0].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0) if len(data["order"]) > 6 else None,
                   ncol=1)
    fig.suptitle(f"Inverted direction noise ({data['method']}, {data['n_states']} states) and the Gaussian prior",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "01_pca2d_prior.png", dpi=150)
    plt.close(fig)

    fig = plt.figure(figsize=(14, 6.5))
    u, w = np.mgrid[0:2 * np.pi:30j, 0:np.pi:15j]
    for j, name in enumerate(("flat", "mean")):
        v = data["views"][name]
        ax = fig.add_subplot(1, 2, j + 1, projection="3d")
        for d in data["order"]:
            m = data["names"] == d
            ax.scatter(*v["scores"][m, :3].T, s=8, alpha=.6, color=color[d], label=d)
        ax.scatter(*v["samples"][:, :3].T, s=5, color="0.35", alpha=.5, label="N(0, I) samples")
        r, o = np.sqrt(v["var"]), v["origin"]
        for k, a in ((1, .5), (2, .25)):
            ax.plot_wireframe(o[0] + k * r * np.cos(u) * np.sin(w), o[1] + k * r * np.sin(u) * np.sin(w),
                              o[2] + k * r * np.cos(w), color="black", lw=.4, alpha=a)
        ax.set(xlabel=f"PC1 ({v['ev'][0]:.0%})", ylabel=f"PC2 ({v['ev'][1]:.0%})", zlabel=f"PC3 ({v['ev'][2]:.0%})",
               title=f"PCA 3-D, {titles[name]}\nblack wireframes: N(0, I) 1σ and 2σ spheres")
        if j == 0:
            ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "02_pca3d_prior.png", dpi=150)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("probe")
    p.add_argument("--out", required=True)
    p.add_argument("--directions", choices=sorted(SELECTIONS), default="translation")
    p.add_argument("--method", default=None)
    p.add_argument("--samples", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = build(args.probe, args.method, args.directions, args.samples, args.seed)
    plot(data, out, args.directions)
    for name, v in data["views"].items():
        dist = np.linalg.norm(v["scores"][:, :2] - v["origin"][:2], axis=1) / np.sqrt(v["var"])
        print(f"[prior] {args.directions} {name}: clusters sit {np.median(dist):.1f}σ from the no-edit point "
              f"(median, PC1-PC2 plane; min {dist.min():.1f}σ)")
    return data


if __name__ == "__main__":
    main()
