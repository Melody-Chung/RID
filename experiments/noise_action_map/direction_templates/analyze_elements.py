"""direction_templates: element actions (dx, dy, dz, rx, ry, rz, gripper) in noise space.

For every probed state and element direction c:
    dz_c = z_c - z_none        (z_none = inversion of the unedited base chunk)
Questions answered in summary.md:
  0. Control: did each edit actually move the robot that way (hit rate)?
  1. PCA of dz: do the 14 element directions form separate clusters?
  2. Cross-state cosine: is dz_c at one state similar to dz_c at other states?
  3. Leave-one-episode-out nearest-centroid accuracy (chance = 1/#directions).
  4. Where does dz_c live: mean dz per (direction, noise action dim).

Usage: python -m experiments.noise_action_map.direction_templates.analyze_elements PROBE.npz --out DIR [--dims act|all]
"""

import argparse
import json
from pathlib import Path

import numpy as np

from rid.directions import SEVEN_DOF, group_of
from rid.metrics import motion_metrics
from rid import noise_analysis as na

DIM_NAMES = ["x", "y", "z", "rx", "ry", "rz", "grip"]


def order(names):
    return sorted(set(names), key=lambda d: (SEVEN_DOF.index(d) if d in SEVEN_DOF else 99, d))


def control_rows(s, c, editors):
    rows = []
    has_motion = "rot_disp" in c and np.isfinite(c["disp"]).any()
    for editor in editors:
        for d in order(c["direction"][(c["editor"] == editor) & (c["direction"] != "none")]):
            idx = np.flatnonzero((c["editor"] == editor) & (c["direction"] == d))
            hits = [motion_metrics(d, c["disp"][i], c["rot_disp"][i], float(c["grip_disp"][i]))["hit"]
                    for i in idx] if has_motion else [np.nan]
            # a no-op edit: the base chunk already had that gripper value
            noop = float(np.mean([np.allclose(c["ref"][i], s["base_env"][int(c["state_idx"][i])], atol=0.05)
                                 for i in idx]))
            rows.append(dict(editor=editor, direction=d, group=group_of(d), n=len(idx),
                             hit_rate=float(np.nanmean(hits)) if np.isfinite(hits).any() else None,
                             recon_mse=float(np.nanmean(c["recon_mse"][idx])) if np.isfinite(c["recon_mse"][idx]).any() else None,
                             noop_edit=noop))
    return rows


def analyze(probe, out, method=None, dims="act", alpha=None):
    s, c, _, meta = na.load_probe(probe)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    methods = [method] if method else na.inversion_editors(meta)
    plt = na.matplotlib_or_none()
    md = ["# direction_templates: element actions in noise space\n", f"Probe: `{probe}`  task: {meta.get('task')}  "
          f"states: {len(s['t'])}  dims: {dims} (act = the 7 action dims of the noise, all = 32)\n",
          "dz = z_direction - z_none, matched by state and inversion method.\n"]
    report = dict(probe=str(probe), dims=dims, control=control_rows(s, c, ["direct", *methods]), methods={})
    md += ["## 0. Control: did the edit move the robot as asked?\n",
           "| Editor | Direction | Group | n | Hit | Action MSE vs prompt | No-op edits |",
           "|---|---|---|---:|---:|---:|---:|"]
    for r in report["control"]:
        f = lambda v, fmt: "n/a" if v is None else format(v, fmt)
        md.append(f"| {r['editor']} | {r['direction']} | {r['group']} | {r['n']} | {f(r['hit_rate'], '.0%')} | "
                  f"{f(r['recon_mse'], '.2e')} | {r['noop_edit']:.0%} |")
    md.append("\nNo-op edits: the base chunk already had that gripper value, so dz is ~0 there.\n")

    for m in methods:
        deltas = na.noise_deltas(c, m)
        if alpha is not None:
            deltas = {k: v for k, v in deltas.items() if abs(k[2] - alpha) < 1e-9}
        if not deltas:
            continue
        keys = list(deltas)
        names = order(k[1] for k in keys)
        labels = np.array([k[1] for k in keys])
        states = np.array([k[0] for k in keys])
        groups = s["episode_seed"][states]
        X = np.stack([na.view(deltas[k], dims) for k in keys])
        scores, _, var, _ = na.pca(X, 3)
        M = na.cross_state_cosine(X, labels, states, names)
        acc, chance = na.nearest_centroid_accuracy(X, labels, groups)
        heat = np.stack([np.mean([deltas[k][:, :7].mean(axis=0) for k in keys if k[1] == n], axis=0)
                         for n in names])
        same = float(np.nanmean(np.diag(M)))
        other = float(np.nanmean(M[~np.eye(len(names), dtype=bool)]))
        report["methods"][m] = dict(n=len(keys), directions=names, pca_var=var.tolist(),
                                    cross_state_cos=M.tolist(), same_dir_cos=same, other_dir_cos=other,
                                    loo_episode_accuracy=acc, chance=chance, mean_dz_per_dim=heat.tolist())
        md += [f"## {m}\n",
               f"- cases: {len(keys)}; PCA explained variance PC1-3: " + ", ".join(f"{v:.1%}" for v in var),
               f"- cross-state cosine, same direction: **{same:.3f}**; different directions: {other:.3f}",
               f"- leave-one-episode-out nearest-centroid accuracy: **{acc:.1%}** (chance {chance:.1%})",
               "", "Mean dz per noise action dim (rows: edited direction; a clean diagonal means the edit "
               "of action dim d mostly changes noise dim d):", "",
               "| direction | " + " | ".join(DIM_NAMES) + " |", "|---|" + "---:|" * 7]
        md += [f"| {n} | " + " | ".join(f"{v:+.3f}" for v in row) + " |" for n, row in zip(names, heat)]
        md.append("")
        if plt is None:
            continue
        tag = m.replace(":", "_")
        cmap = plt.get_cmap("tab20")
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
        for j, n in enumerate(names):
            sel = labels == n
            axes[0].scatter(scores[sel, 0], scores[sel, 1], s=12, color=cmap(j % 20), label=n, alpha=.75)
            axes[1].scatter(scores[sel, 0], scores[sel, 2], s=12, color=cmap(j % 20), alpha=.75)
        axes[0].set_xlabel(f"PC1 ({var[0]:.0%})"); axes[0].set_ylabel(f"PC2 ({var[1]:.0%})")
        axes[1].set_xlabel(f"PC1 ({var[0]:.0%})"); axes[1].set_ylabel(f"PC3 ({var[2]:.0%})")
        axes[0].legend(fontsize=7, ncol=2, markerscale=1.5)
        fig.suptitle(f"direction_templates PCA of dz = z_dir - z_none ({m}, dims={dims})")
        fig.tight_layout(); fig.savefig(out / f"01_pca_{tag}.png", dpi=140); plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        for ax, mat, title, lim in [(axes[0], M, "cross-state cosine", 1), (axes[1], heat, "mean dz per noise dim", None)]:
            lim = lim or max(float(np.abs(mat).max()), 1e-9)
            im = ax.imshow(mat, cmap="RdBu_r", vmin=-lim, vmax=lim)
            ax.set_yticks(range(len(names)), names)
            ax.set_xticks(range(mat.shape[1]), names if mat.shape[1] == len(names) else DIM_NAMES, rotation=90)
            ax.set_title(title); fig.colorbar(im, ax=ax, shrink=.8)
        fig.tight_layout(); fig.savefig(out / f"02_cosine_and_dims_{tag}.png", dpi=140); plt.close(fig)
    (out / "elements.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("probe")
    p.add_argument("--out", required=True)
    p.add_argument("--method", default=None, help="one inversion editor; default: all in the probe")
    p.add_argument("--dims", choices=["act", "all"], default="act")
    p.add_argument("--alpha", type=float, default=None, help="only this alpha (default: all)")
    a = p.parse_args(argv)
    analyze(a.probe, a.out, a.method, a.dims, a.alpha)


if __name__ == "__main__":
    main()
