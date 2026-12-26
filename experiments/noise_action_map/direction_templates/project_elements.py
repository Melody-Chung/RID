"""direction_templates follow-up: PCA on a subset of directions (e.g. xyz only) and 7-D -> 3-D projections.

Per case, dz = z_c - z_none (same state, same inversion). Two feature views:
  flat   dz[:, :7] flattened over the chunk (H*7 dims), as in analyze_elements
  mean   dz[:, :7] averaged over chunk rows -> one 7-D vector (one value per noise action dim)

Outputs for the chosen directions:
  01_pca2d.png     PCA (2 components) of the flat and the mean view
  02_pca3d.png     PCA (3 components), 3-D scatter
  03_proj3d.png    7-D -> 3-D, three ways (mean view):
                     pca      first 3 principal components (unsupervised)
                     axes     noise dims x, y, z taken directly (no fitting)
                     readout  linear map 7 -> 3 fit on other episodes to alpha * v_xyz
                              (leave-one-episode-out, so every point is held out)
  summary.md / project.json  explained variance, held-out R^2 and direction accuracy per projection

Usage:
  python -m experiments.noise_action_map.direction_templates.project_elements PROBE.npz --out DIR [--directions translation]
  --directions: translation | rotation | gripper | all | comma list such as +x,-x,+z
"""

import argparse
import json
from pathlib import Path

import numpy as np

from rid import noise_analysis as na
from rid.directions import CANONICAL, ROTATIONS, SEVEN_DOF, action_vector

GROUPS = {"translation": CANONICAL, "rotation": ROTATIONS, "gripper": ("+g", "-g"), "all": SEVEN_DOF}
AXES3 = {"translation": (0, 1, 2), "rotation": (3, 4, 5)}


def select(spec):
    return list(GROUPS[spec]) if spec in GROUPS else [d.strip() for d in spec.split(",") if d.strip()]


def target_of(names, alphas, dims):
    """alpha * the asked action vector restricted to `dims` (the 3-D 'readable' target)."""
    return np.stack([a * action_vector(d)[list(dims)] for d, a in zip(names, alphas)])


def loo_readout(X, Y, groups, ridge=1e-3):
    """Leave-one-episode-out linear map X -> Y (with bias). Returns held-out predictions."""
    pred = np.full(Y.shape, np.nan)
    Xb = np.hstack([X, np.ones((len(X), 1))])
    for g in np.unique(groups):
        tr, te = groups != g, groups == g
        if not tr.any():
            continue
        A = Xb[tr]
        W = np.linalg.solve(A.T @ A + ridge * np.eye(A.shape[1]), A.T @ Y[tr])
        pred[te] = Xb[te] @ W
    return pred


def r2(Y, P):
    ok = np.isfinite(P).all(axis=1)
    if not ok.any():
        return [float("nan")] * Y.shape[1]
    Y, P = Y[ok], P[ok]
    return [float(1 - np.sum((Y[:, j] - P[:, j]) ** 2) / max(np.sum((Y[:, j] - Y[:, j].mean()) ** 2), 1e-12))
            for j in range(Y.shape[1])]


def direction_accuracy(P, names, alphas, dims):
    """Nearest asked direction (cosine) among the selected ones, using the projected point."""
    names = np.asarray(names)
    on_axes = {d for d in set(names) if np.any(action_vector(d)[list(dims)])}
    cands = sorted(on_axes)          # directions with no component on these 3 axes are left out
    if not cands:
        return float("nan")
    U = na.unit_rows(np.stack([action_vector(d)[list(dims)] for d in cands]))
    ok = np.isfinite(P).all(axis=1) & np.isin(names, cands)
    if not ok.any():
        return float("nan")
    guess = np.asarray(cands)[np.argmax(na.unit_rows(P[ok]) @ U.T, axis=1)]
    return float(np.mean(guess == names[ok]))


def analyze(probe, out, method=None, directions="translation", alpha=None):
    s, c, _, meta = na.load_probe(probe)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    method = method or na.inversion_editors(meta)[0]
    wanted = select(directions)
    deltas = {k: v for k, v in na.noise_deltas(c, method).items()
              if k[1] in wanted and (alpha is None or abs(k[2] - alpha) < 1e-9)}
    if not deltas:
        raise ValueError(f"No cases for {wanted} with {method}")
    keys = list(deltas)
    names = np.array([k[1] for k in keys])
    alphas = np.array([k[2] for k in keys])
    groups = s["episode_seed"][np.array([k[0] for k in keys])]
    order = [d for d in SEVEN_DOF if d in set(names)] + sorted(set(names) - set(SEVEN_DOF))
    flat = np.stack([na.view(deltas[k], "act") for k in keys])
    mean7 = np.stack([deltas[k][:, :7].mean(axis=0) for k in keys])

    # which 3 action dims define the readable target: the group's own axes if the
    # selection is one group, else the three action dims the selection uses most
    used = np.abs(np.stack([action_vector(d) for d in order])).sum(axis=0)
    group = directions if directions in AXES3 else None
    dims3 = AXES3[group] if group else tuple(sorted(np.argsort(-used)[:3].tolist()))
    target = target_of(names, alphas, dims3)

    report = dict(probe=str(probe), method=method, directions=order, n=len(keys), target_dims=list(dims3))
    proj = {}
    for view_name, X in (("flat", flat), ("mean", mean7)):
        sc, comps, var, _ = na.pca(X, 3)
        acc, chance = na.nearest_centroid_accuracy(X, names, groups)
        report[f"pca_{view_name}"] = dict(explained=var.tolist(), loo_accuracy=acc, chance=chance)
        proj[f"pca_{view_name}"] = sc
    proj["axes"] = mean7[:, list(dims3)]
    proj["readout"] = loo_readout(mean7, target, groups)
    proj["readout_flat"] = loo_readout(flat, target, groups, ridge=1.0)
    for name in ("pca_mean", "axes", "readout", "readout_flat"):
        P = proj[name]
        # PCA / raw axes are not in target units: fit a held-out linear map 3 -> 3 to score them fairly
        P_eval = P if name.startswith("readout") else loo_readout(P, target, groups)
        report[f"proj_{name}"] = dict(heldout_r2=r2(target, P_eval),
                            direction_accuracy=direction_accuracy(P_eval, names, alphas, dims3))

    dim_names = ["x", "y", "z", "rx", "ry", "rz", "grip"]
    tn = "/".join(dim_names[d] for d in dims3)
    md = [f"# direction_templates projection: {', '.join(order)}\n",
          f"Probe: `{probe}`  method: {method}  cases: {len(keys)}  readable target: alpha * v on ({tn})\n",
          "## PCA\n", "| View | PC1 | PC2 | PC3 | held-out nearest-centroid acc. | chance |", "|---|---:|---:|---:|---:|---:|"]
    for v in ("flat", "mean"):
        r = report[f"pca_{v}"]
        md.append(f"| {v} ({'H x 7' if v == 'flat' else '7-D mean over chunk'}) | "
                  + " | ".join(f"{x:.1%}" for x in r["explained"]) + f" | {r['loo_accuracy']:.1%} | {r['chance']:.1%} |")
    md += ["\n## 7-D -> 3-D\n",
           "Scored on held-out episodes: R^2 of predicting alpha * v on the target axes, and the share of "
           "cases whose projected point is nearest (cosine) to the asked direction.\n",
           f"| Projection | R^2 {dim_names[dims3[0]]} | R^2 {dim_names[dims3[1]]} | R^2 {dim_names[dims3[2]]} | direction acc. |",
           "|---|---:|---:|---:|---:|"]
    labels = {"pca_mean": "PCA top-3 (unsupervised)", "axes": f"noise dims {tn} directly (no fit)",
              "readout": "linear readout 7 -> 3 (mean view)", "readout_flat": "linear readout H*7 -> 3 (flat view)"}
    for name, lab in labels.items():
        r = report[f"proj_{name}"]
        md.append(f"| {lab} | " + " | ".join(f"{x:.3f}" for x in r["heldout_r2"]) + f" | {r['direction_accuracy']:.1%} |")
    (out / "project.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "summary.md").write_text("\n".join(md) + "\n")

    plt = na.matplotlib_or_none()
    if plt is not None:
        cmap = plt.get_cmap("tab20")
        color = {d: cmap(i % 20) for i, d in enumerate(order)}
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for ax, v in zip(axes, ("flat", "mean")):
            P, var = proj[f"pca_{v}"], report[f"pca_{v}"]["explained"]
            for d in order:
                m = names == d
                ax.scatter(P[m, 0], P[m, 1], s=10, alpha=.6, color=color[d], label=d)
            ax.set(xlabel=f"PC1 ({var[0]:.0%})", ylabel=f"PC2 ({var[1]:.0%})", title=f"PCA, {v} view")
        axes[0].legend(fontsize=8, markerscale=2)
        fig.tight_layout(); fig.savefig(out / "01_pca2d.png", dpi=140); plt.close(fig)

        def scatter3(ax, P, title, labels3):
            for d in order:
                m = names == d
                ax.scatter(P[m, 0], P[m, 1], P[m, 2], s=8, alpha=.6, color=color[d], label=d)
            ax.set_xlabel(labels3[0]); ax.set_ylabel(labels3[1]); ax.set_zlabel(labels3[2]); ax.set_title(title, fontsize=10)

        fig = plt.figure(figsize=(12, 5.5))
        for i, v in enumerate(("flat", "mean")):
            ax = fig.add_subplot(1, 2, i + 1, projection="3d")
            var = report[f"pca_{v}"]["explained"]
            scatter3(ax, proj[f"pca_{v}"], f"PCA 3-D, {v} view", [f"PC{j + 1} ({var[j]:.0%})" for j in range(3)])
        fig.axes[0].legend(fontsize=7, markerscale=2)
        fig.subplots_adjust(left=.02, right=.98, top=.86, bottom=.04, wspace=.12)
        fig.savefig(out / "02_pca3d.png", dpi=140); plt.close(fig)

        fig = plt.figure(figsize=(17, 5.5))
        for i, name in enumerate(("pca_mean", "axes", "readout")):
            ax = fig.add_subplot(1, 3, i + 1, projection="3d")
            lab3 = ([f"PC{j + 1}" for j in range(3)] if name == "pca_mean"
                    else [f"noise {dim_names[d]}" for d in dims3] if name == "axes"
                    else [f"pred {dim_names[d]}" for d in dims3])
            r = report[f"proj_{name}"]
            scatter3(ax, proj[name], f"{labels[name]}\nheld-out dir. acc. {r['direction_accuracy']:.0%}", lab3)
        fig.axes[0].legend(fontsize=7, markerscale=2)
        fig.subplots_adjust(left=.02, right=.98, top=.86, bottom=.04, wspace=.12)
        fig.savefig(out / "03_proj3d.png", dpi=140); plt.close(fig)
    print("\n".join(md))
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("probe")
    p.add_argument("--out", required=True)
    p.add_argument("--method", default=None, help="inversion editor (default: the probe's first)")
    p.add_argument("--directions", default="translation")
    p.add_argument("--alpha", type=float, default=None)
    a = p.parse_args(argv)
    analyze(a.probe, a.out, a.method, a.directions, a.alpha)


if __name__ == "__main__":
    main()
