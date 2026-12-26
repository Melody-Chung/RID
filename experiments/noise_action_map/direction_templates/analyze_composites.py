"""direction_templates (composites): composite actions (e.g. right-up = +x+z) vs their element actions in noise space.

The composite prompt adds the element offsets together (alpha on every element
axis). At each state, with dz = z_dir - z_none:
  additivity   cos(dz_ab, dz_a + dz_b), relative error ||dz_ab - (dz_a + dz_b)|| / ||dz_ab||
  fit          least squares dz_ab ~ w_a dz_a + w_b dz_b  (w ~ 1, 1 and R^2 ~ 1 = additive)
  baseline     the same cosine against dz_a + dz_c for an element c that is NOT in the composite
  template     the same, with the per-direction means over states (what template_transfer would add)
Also the action-level analogue (decoded chunk change) and whether the composite moved the robot.

Usage: python -m experiments.noise_action_map.direction_templates.analyze_composites PROBE.npz --out DIR [--dims act|all]
"""

import argparse
import json
from pathlib import Path

import numpy as np

from rid import noise_analysis as na
from rid.directions import elements
from rid.metrics import motion_metrics


def cos(a, b):
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def fit(target, parts):
    A = np.stack(parts, axis=1)
    w, *_ = np.linalg.lstsq(A, target, rcond=None)
    resid = target - A @ w
    r2 = 1 - float(resid @ resid) / max(float(np.sum((target - target.mean()) ** 2)), 1e-12)
    return w, r2


def composite_stats(deltas, composites, singles, dims):
    """Per (state, alpha, composite) additivity numbers."""
    rows = []
    by_key = {(k[0], k[2]): {} for k in deltas}
    for (si, d, a), v in deltas.items():
        by_key[(si, a)][d] = na.view(v, dims)
    for (si, a), dz in by_key.items():
        for comp in composites:
            parts = elements(comp)
            if comp not in dz or any(p not in dz for p in parts):
                continue
            summed = sum(dz[p] for p in parts)
            w, r2 = fit(dz[comp], [dz[p] for p in parts])
            others = [x for x in singles if x not in parts and x in dz
                      and x.lstrip("+-") not in {p.lstrip("+-") for p in parts}]
            control = [cos(dz[comp], dz[parts[0]] + dz[o]) for o in others]
            rows.append(dict(state=si, alpha=a, composite=comp, cos_sum=cos(dz[comp], summed),
                             rel_err=float(np.linalg.norm(dz[comp] - summed) / max(np.linalg.norm(dz[comp]), 1e-12)),
                             norm_ratio=float(np.linalg.norm(dz[comp]) / max(np.linalg.norm(summed), 1e-12)),
                             weights=w.tolist(), r2=r2,
                             cos_parts=[cos(dz[comp], dz[p]) for p in parts],
                             cos_control=float(np.mean(control)) if control else np.nan))
    return rows


def analyze(probe, out, method=None, dims="act"):
    s, c, _, meta = na.load_probe(probe)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    methods = [method] if method else na.inversion_editors(meta)
    directions = [d for d in meta["directions"] if ">" not in d]
    composites = [d for d in directions if len(elements(d)) > 1]
    singles = [d for d in directions if len(elements(d)) == 1]
    if not composites:
        raise ValueError("Probe has no composite directions such as '+x+z'")
    plt = na.matplotlib_or_none()
    md = ["# direction_templates (composites): composite actions vs element actions in noise space\n",
          f"Probe: `{probe}`  states: {len(s['t'])}  dims: {dims}\n",
          "cos(sum) = cos(dz_ab, dz_a + dz_b); control = cos(dz_ab, dz_a + dz_c) with c an unrelated "
          "element; w = least-squares weights in dz_ab ~ w_a dz_a + w_b dz_b. Additive noise: "
          "cos(sum) and R2 near 1, w near (1, 1), and cos(sum) clearly above control.\n"]
    report = dict(probe=str(probe), dims=dims, methods={})

    # Did the composite actually move the robot both ways?
    if "rot_disp" in c and np.isfinite(c["disp"]).any():
        md += ["## Control: robot motion hit rate\n", "| Editor | Composite | Hit |", "|---|---|---:|"]
        for editor in ["direct", *methods]:
            for comp in composites:
                idx = np.flatnonzero((c["editor"] == editor) & (c["direction"] == comp))
                h = [motion_metrics(comp, c["disp"][i], c["rot_disp"][i], float(c["grip_disp"][i]))["hit"] for i in idx]
                md.append(f"| {editor} | {comp} | {np.nanmean(h):.0%} |")
        md.append("")

    for m in methods:
        deltas = na.noise_deltas(c, m)
        rows = composite_stats(deltas, composites, singles, dims)
        # template level: mean over states per (direction, alpha)
        means = {}
        for (si, d, a), v in deltas.items():
            means.setdefault((d, a), []).append(v)
        tmpl = {(0, d, a): np.mean(v, axis=0) for (d, a), v in means.items()}
        trows = composite_stats(tmpl, composites, singles, dims)
        # action level: decoded chunk change (first exec steps) relative to the base chunk
        k = int(meta.get("exec_steps", 10))
        act = {}
        for i in np.flatnonzero(c["editor"] == m):
            d = str(c["direction"][i])
            if d != "none":
                act[(int(c["state_idx"][i]), d, float(c["alpha"][i]))] = (
                    c["actions"][i][:k] - s["base_env"][int(c["state_idx"][i])][:k]).astype(np.float64)
        arows = composite_stats(act, composites, singles, "all")
        summary = []
        md += [f"## {m}\n", "| Composite | n | cos(sum) | control | rel. err | |dz_ab|/|sum| | w | R2 | "
               "template cos(sum) | action cos(sum) |", "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|"]
        for comp in composites:
            r = [x for x in rows if x["composite"] == comp]
            if not r:
                continue
            t = [x for x in trows if x["composite"] == comp]
            ar = [x for x in arows if x["composite"] == comp]
            mean = lambda f, rr=r: float(np.nanmean([x[f] for x in rr]))
            w = np.mean([x["weights"] for x in r], axis=0)
            row = dict(composite=comp, n=len(r), cos_sum=mean("cos_sum"), cos_control=mean("cos_control"),
                       rel_err=mean("rel_err"), norm_ratio=mean("norm_ratio"), weights=w.tolist(), r2=mean("r2"),
                       template_cos_sum=float(np.mean([x["cos_sum"] for x in t])) if t else None,
                       action_cos_sum=mean("cos_sum", ar) if ar else None)
            summary.append(row)
            md.append(f"| {comp} | {row['n']} | {row['cos_sum']:.3f} | {row['cos_control']:.3f} | {row['rel_err']:.3f} | "
                      f"{row['norm_ratio']:.2f} | ({', '.join(f'{x:.2f}' for x in w)}) | {row['r2']:.3f} | "
                      f"{row['template_cos_sum'] if row['template_cos_sum'] is None else format(row['template_cos_sum'], '.3f')} | "
                      f"{row['action_cos_sum'] if row['action_cos_sum'] is None else format(row['action_cos_sum'], '.3f')} |")
        md.append("")
        report["methods"][m] = dict(per_composite=summary, per_state=rows)
        if plt is None or not rows:
            continue
        tag = m.replace(":", "_")
        # PCA: singles, composites and the predicted sums in one plane
        keys = list(deltas)
        X = np.stack([na.view(deltas[kk], dims) for kk in keys])
        _, comps, var, mean0 = na.pca(X, 2)
        cmap = plt.get_cmap("tab20")
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
        for j, d in enumerate(directions):
            sel = [kk for kk in keys if kk[1] == d]
            P = (np.stack([na.view(deltas[kk], dims) for kk in sel]) - mean0) @ comps.T
            axes[0].scatter(P[:, 0], P[:, 1], s=10 if d in singles else 22, marker="o" if d in singles else "*",
                            color=cmap(j % 20), label=d, alpha=.7)
            centre = P.mean(axis=0)
            axes[0].annotate(d, centre, fontsize=8, weight="bold" if d in composites else None)
        for comp in composites:
            parts = elements(comp)
            if all((p, a) in means for p in parts for a in [keys[0][2]]):
                pred = sum(np.mean(means[(p, keys[0][2])], axis=0) for p in parts)
                pp = (na.view(pred, dims) - mean0) @ comps.T
                axes[0].scatter(*pp, marker="x", color="black", s=50)
                axes[0].annotate(f"{'+'.join(parts)} (sum)", pp, fontsize=7, color="gray")
        axes[0].set_xlabel(f"PC1 ({var[0]:.0%})"); axes[0].set_ylabel(f"PC2 ({var[1]:.0%})")
        axes[0].legend(fontsize=7, ncol=2); axes[0].set_title("dz: singles (o), composites (*), sum of element means (x)")
        names = [x["composite"] for x in summary]
        xs = np.arange(len(names))
        axes[1].bar(xs - .2, [x["cos_sum"] for x in summary], .4, label="cos(dz_ab, dz_a+dz_b)")
        axes[1].bar(xs + .2, [x["cos_control"] for x in summary], .4, label="control (unrelated element)")
        axes[1].set_xticks(xs, names, rotation=30); axes[1].set_ylim(-.2, 1); axes[1].legend()
        axes[1].set_title("additivity per state")
        fig.tight_layout(); fig.savefig(out / f"01_composite_{tag}.png", dpi=140); plt.close(fig)
    (out / "composites.json").write_text(json.dumps(report, indent=2, default=float) + "\n")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("probe")
    p.add_argument("--out", required=True)
    p.add_argument("--method", default=None)
    p.add_argument("--dims", choices=["act", "all"], default="act")
    a = p.parse_args(argv)
    analyze(a.probe, a.out, a.method, a.dims)


if __name__ == "__main__":
    main()
