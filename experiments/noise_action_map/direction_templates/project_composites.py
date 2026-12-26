"""direction_templates (composites) in 3-D: composite noise vs the sum of its element noises.

Per case, dz = z_c - z_none averaged over chunk rows -> one 7-D vector. Two
3-D views:
  axes        noise dims x, y, z taken directly (no fitting)
  single_pca  PCA fit on the SINGLE directions only; composites are projected
              onto that fixed basis (so they play no part in choosing the axes)

For each composite ab = a + b, mean over states of dz_ab is compared with
mean dz_a + mean dz_b in each 3-D view: cosine, norm ratio and the share of the
7-D vector kept by the view. Per-state cosines are reported too.

Outputs: 01_overview3d.png (all clouds, both views), 02_parallelograms.png
(one panel per composite: dz_a, dz_b, dz_a + dz_b and the measured dz_ab as
arrows from the origin), summary.md, project.json.

Usage: python -m experiments.noise_action_map.direction_templates.project_composites PROBE.npz --out DIR [--method inv:flowdagger]
"""

import argparse
import json
from pathlib import Path

import numpy as np

from rid import noise_analysis as na
from rid.directions import elements

DIM_NAMES = ["x", "y", "z", "rx", "ry", "rz", "grip"]


def cos(a, b):
    na_, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na_ * nb)) if na_ > 1e-12 and nb > 1e-12 else float("nan")


def analyze(probe, out, method=None, alpha=None):
    s, c, _, meta = na.load_probe(probe)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    method = method or na.inversion_editors(meta)[0]
    deltas = {k: v[:, :7].mean(axis=0) for k, v in na.noise_deltas(c, method).items()
              if ">" not in k[1] and (alpha is None or abs(k[2] - alpha) < 1e-9)}
    directions = [d for d in meta["directions"] if ">" not in d]
    singles = [d for d in directions if len(elements(d)) == 1]
    composites = [d for d in directions if len(elements(d)) > 1 and all(p in singles for p in elements(d))]
    if not composites:
        raise ValueError("Probe has no composite directions whose elements were also probed")
    keys = list(deltas)
    names = np.array([k[1] for k in keys])
    X7 = np.stack([deltas[k] for k in keys])
    mean = {d: X7[names == d].mean(axis=0) for d in directions if (names == d).any()}

    single_rows = np.isin(names, singles)
    _, comps, var, centre = na.pca(X7[single_rows], 3)
    views = {
        "axes": dict(f=lambda V: np.asarray(V)[..., :3], labels=["noise x", "noise y", "noise z"],
                     title="noise dims x, y, z (no fit)"),
        # no centring: arrows from the origin must keep dz = 0 at the origin
        "single_pca": dict(f=lambda V: np.asarray(V) @ comps.T,
                           labels=[f"PC{j + 1} ({var[j]:.0%})" for j in range(3)],
                           title="PCA fit on single directions only"),
    }

    rows = []
    for comp in composites:
        a, b = elements(comp)
        pred7 = mean[a] + mean[b]
        r = dict(composite=comp, a=a, b=b, cos7=cos(mean[comp], pred7),
                 norm_ratio7=float(np.linalg.norm(mean[comp]) / np.linalg.norm(pred7)))
        # per state, in 7-D
        by_state = {}
        for (si, d, al), v in deltas.items():
            by_state.setdefault((si, al), {})[d] = v
        per = [cos(v[comp], v[a] + v[b]) for v in by_state.values() if all(x in v for x in (comp, a, b))]
        r["cos7_per_state"] = float(np.nanmean(per)) if per else float("nan")
        for name, view in views.items():
            pc, pp = view["f"](mean[comp]), view["f"](pred7)
            r[name] = dict(composite=pc.tolist(), sum=pp.tolist(), cos=cos(pc, pp),
                           norm_ratio=float(np.linalg.norm(pc) / max(np.linalg.norm(pp), 1e-12)),
                           kept=float(np.linalg.norm(pc) ** 2 / max(np.linalg.norm(mean[comp]) ** 2, 1e-12)))
        rows.append(r)

    md = ["# direction_templates (composites) in 3-D: composite noise vs sum of element noises\n",
          f"Probe: `{probe}`  method: {method}  cases: {len(keys)}\n",
          "dz averaged over chunk rows (7-D). 'kept' = share of the composite's 7-D squared norm "
          "that the 3-D view shows; low kept means the composite lives mostly outside those 3 axes "
          "(e.g. the gripper part of +z+g). single_pca explains "
          + ", ".join(f"{v:.1%}" for v in var) + " of the single-direction variance.\n",
          "| Composite | cos 7-D (means) | cos 7-D (per state) | |ab|/|a+b| 7-D | axes: cos | axes: kept | "
          "single-PCA: cos | single-PCA: kept |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        md.append(f"| {r['composite']} | {r['cos7']:.3f} | {r['cos7_per_state']:.3f} | {r['norm_ratio7']:.2f} | "
                  f"{r['axes']['cos']:.3f} | {r['axes']['kept']:.0%} | "
                  f"{r['single_pca']['cos']:.3f} | {r['single_pca']['kept']:.0%} |")
    md += ["", "3-D coordinates (noise x, y, z) of the composite mean vs the element sum:", "",
           "| Composite | measured dz_ab | dz_a + dz_b |", "|---|---|---|"]
    for r in rows:
        f3 = lambda v: "(" + ", ".join(f"{x:+.2f}" for x in v) + ")"
        md.append(f"| {r['composite']} | {f3(r['axes']['composite'])} | {f3(r['axes']['sum'])} |")
    report = dict(probe=str(probe), method=method, singles=singles, composites=composites,
                  single_pca_explained=var.tolist(), rows=rows)
    (out / "project.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "summary.md").write_text("\n".join(md) + "\n")

    plt = na.matplotlib_or_none()
    if plt is not None:
        cmap = plt.get_cmap("tab20")
        color = {d: cmap(i % 20) for i, d in enumerate(directions)}
        fig = plt.figure(figsize=(15, 6.5))
        for i, (name, view) in enumerate(views.items()):
            ax = fig.add_subplot(1, 2, i + 1, projection="3d")
            for d in directions:
                if not (names == d).any():
                    continue
                P = view["f"](X7[names == d])
                single = d in singles
                ax.scatter(P[:, 0], P[:, 1], P[:, 2], s=6 if single else 14, marker="o" if single else "^",
                           alpha=.35 if single else .7, color=color[d], label=d)
            for r in rows:
                p = view["f"](mean[r["a"]] + mean[r["b"]])
                ax.scatter(*p, marker="x", s=70, color="black")
                ax.text(*p, f" {r['composite']} sum", fontsize=7)
            ax.set_xlabel(view["labels"][0]); ax.set_ylabel(view["labels"][1]); ax.set_zlabel(view["labels"][2])
            ax.set_title(f"{view['title']}\no single  ^ composite  x = mean a + mean b", fontsize=10)
        fig.axes[0].legend(fontsize=7, ncol=2, markerscale=2, loc="upper left")
        fig.subplots_adjust(left=.02, right=.98, top=.88, bottom=.04, wspace=.1)
        fig.savefig(out / "01_overview3d.png", dpi=140); plt.close(fig)

        n = len(rows)
        cols = min(3, n)
        fig = plt.figure(figsize=(5.2 * cols, 4.8 * ((n + cols - 1) // cols)))
        f = views["axes"]["f"]
        for i, r in enumerate(rows):
            ax = fig.add_subplot((n + cols - 1) // cols, cols, i + 1, projection="3d")
            for d, mk in ((r["a"], "o"), (r["b"], "o"), (r["composite"], "^")):
                P = f(X7[names == d])
                ax.scatter(P[:, 0], P[:, 1], P[:, 2], s=6, alpha=.25, color=color[d], marker=mk)
            va, vb, vab = f(mean[r["a"]]), f(mean[r["b"]]), f(mean[r["composite"]])
            for v, col, lab in ((va, color[r["a"]], r["a"]), (vb, color[r["b"]], r["b"]),
                                (va + vb, "black", "a + b"), (vab, "red", r["composite"])):
                ax.quiver(0, 0, 0, *v, color=col, lw=2, arrow_length_ratio=.08)
                ax.text(*v, f" {lab}", fontsize=8, color=col)
            for start, v in ((va, vb), (vb, va)):   # parallelogram edges
                ax.plot(*zip(start, start + v), ls=":", color="gray", lw=1)
            lim = max(np.abs(np.stack([va, vb, va + vb, vab])).max(), 1e-6) * 1.15
            ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
            ax.set_xlabel("noise x"); ax.set_ylabel("noise y"); ax.set_zlabel("noise z")
            ax.set_title(f"{r['composite']}: cos(ab, a+b) = {r['axes']['cos']:.3f}, "
                         f"|ab|/|a+b| = {r['axes']['norm_ratio']:.2f}", fontsize=9)
        fig.subplots_adjust(left=.02, right=.98, top=.95, bottom=.03, wspace=.08, hspace=.15)
        fig.savefig(out / "02_parallelograms.png", dpi=140); plt.close(fig)
    print("\n".join(md))
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("probe")
    p.add_argument("--out", required=True)
    p.add_argument("--method", default=None)
    p.add_argument("--alpha", type=float, default=None)
    a = p.parse_args(argv)
    analyze(a.probe, a.out, a.method, a.alpha)


if __name__ == "__main__":
    main()
