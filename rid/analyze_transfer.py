"""CPU-only reports for frozen pi0 noise transfer; NumPy and Matplotlib only."""

import argparse
import json
from pathlib import Path

import numpy as np

from rid.directions import CANONICAL, action_vector, direction_vector, group_of
from rid.metrics import motion_metrics
from rid.noise_transfer import EDITORS
from rid.action_execution import require_current_execution

MIN_MOTION_M = 1e-4


def cluster_interval(values, groups, seed=0):
    """95% interval by resampling whole episodes, retaining within-episode cases."""
    values, groups = np.asarray(values), np.asarray(groups)
    valid = np.isfinite(values)
    values, groups = values[valid], groups[valid]
    names = np.unique(groups)
    if len(names) < 2:
        return None
    sums = np.array([values[groups == g].sum() for g in names])
    counts = np.array([(groups == g).sum() for g in names])
    draws = np.random.default_rng(seed).integers(0, len(names), (2000, len(names)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return np.quantile(means, [.025, .975]).tolist()


def _finite(value):
    """JSON-safe copy: NaN/inf (e.g. translation metrics of rotation directions) -> null."""
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def finite_mean(values):
    values = np.asarray(values)
    return float(np.mean(values[np.isfinite(values)])) if np.isfinite(values).any() else None


def analyze(source, plots=True):
    source = Path(source).resolve()
    out = source.parent
    with np.load(source, allow_pickle=False) as archive:
        s = {k[2:]: archive[k] for k in archive.files if k.startswith("s_")}
        c = {k[2:]: archive[k] for k in archive.files if k.startswith("c_")}
        meta = json.loads(str(archive["meta_json"]))
    require_current_execution(meta)
    if meta["target_state_inversions"] != 0:
        raise ValueError("Transfer report requires zero target-state inversions")
    if meta["same_task"] and set(s["init_index"]) & set(meta["blocked_train_init_indices"]):
        raise ValueError("Training and test initial states overlap")
    if not np.isfinite(c["disp"]).all():
        raise ValueError("Nonfinite control measurements")
    indices = c["state_idx"].astype(int)
    groups = s["episode_seed"][indices]
    unit = np.stack([direction_vector(d) for d in CANONICAL])
    translational = np.array([group_of(str(d)) == "translation" for d in c["direction"]])
    requested = np.stack([direction_vector(str(d)) if t else np.zeros(3)
                          for d, t in zip(c["direction"], translational)])
    norm = np.linalg.norm(c["disp"], axis=1)
    proj = np.sum(c["disp"] * requested, axis=1)
    perp = np.linalg.norm(c["disp"] - proj[:, None] * requested, axis=1)
    chosen = np.argmax(c["disp"] @ unit.T, axis=1)
    if "rot_disp" in c:
        # 7-DOF data: translation, rotation and gripper each judged on their own motion.
        hit = np.array([motion_metrics(str(d), c["disp"][i], c["rot_disp"][i], float(c["grip_disp"][i]))["hit"]
                        for i, d in enumerate(c["direction"])], float)
        proj = np.where(translational, proj, np.nan)
        perp = np.where(translational, perp, np.nan)
    else:
        hit = ((norm > MIN_MOTION_M) & (np.asarray(CANONICAL)[chosen] == c["direction"])).astype(float)
    # Action-space alignment: does the decoded chunk move toward the requested
    # 7-D direction? Mean over executed steps of (actions - baseline actions).
    k = int(meta.get("exec_steps", c["actions"].shape[1]))
    delta = (c["actions"][:, :k] - s["base_env"][indices][:, :k]).mean(axis=1)
    target = np.stack([action_vector(str(d)) for d in c["direction"]])
    target_unit = target / np.linalg.norm(target, axis=1, keepdims=True)
    action_proj = np.sum(delta * target_unit, axis=1)
    action_cos = action_proj / np.maximum(np.linalg.norm(delta, axis=1), 1e-9)
    action_cos[np.linalg.norm(delta, axis=1) < 1e-6] = 0.0
    direct = {}
    for i in np.flatnonzero(c["editor"] == "direct"):
        key = (int(indices[i]), str(c["direction"][i]), float(c["alpha"][i]))
        if key in direct:
            raise ValueError("Duplicate direct-action reference")
        direct[key] = proj[i]
    relative = np.full_like(proj, np.nan)
    for i in range(len(proj)):
        key = (int(indices[i]), str(c["direction"][i]), float(c["alpha"][i]))
        if key not in direct:
            raise ValueError(f"Missing paired direct reference: {key}")
        denominator = direct[key]
        if denominator > MIN_MOTION_M:
            relative[i] = proj[i] / denominator
    rows = []
    for editor in EDITORS:
        for alpha in meta["alphas"]:
            mask = (c["editor"] == editor) & np.isclose(c["alpha"], alpha)
            if not mask.any():
                continue
            row = dict(editor=editor, alpha=alpha, n=int(mask.sum()),
                       hit_rate=float(np.nanmean(hit[mask])),
                       hit_ci95=cluster_interval(hit[mask], groups[mask]),
                       projection_cm=float(np.nanmean(proj[mask]) * 100) if np.isfinite(proj[mask]).any() else float("nan"),
                       projection_cm_ci95=cluster_interval(proj[mask] * 100, groups[mask]),
                       perpendicular_cm=float(np.nanmean(perp[mask]) * 100) if np.isfinite(perp[mask]).any() else float("nan"),
                       relative_to_direct=finite_mean(relative[mask]),
                       relative_to_direct_ci95=cluster_interval(relative[mask], groups[mask]),
                       action_mse=float(c["recon_mse"][mask].mean()),
                       action_align_cos=float(action_cos[mask].mean()),
                       action_align_cos_ci95=cluster_interval(action_cos[mask], groups[mask]),
                       action_proj=float(action_proj[mask].mean()),
                       gripper_change=float(c["grip_change"][mask].mean()))
            rows.append(row)
    by_direction = []
    for editor in ("transfer", "naive", "shuffled", "random", "direct"):
        for direction in meta["directions"]:
            mask = (c["editor"] == editor) & (c["direction"] == direction)
            if mask.any():
                by_direction.append(dict(editor=editor, direction=direction, group=group_of(direction),
                                         n=int(mask.sum()), hit_rate=float(np.nanmean(hit[mask])),
                                         action_align_cos=float(action_cos[mask].mean()),
                                         action_proj=float(action_proj[mask].mean())))
    report = dict(source=str(source), completed=meta["completed"], states=len(s["episode_seed"]),
                  episodes=len(np.unique(s["episode_seed"])), cases=len(indices),
                  elapsed_s=meta["elapsed_s"], task=meta["task"],
                  training=meta["training"], test_episode_seeds=np.unique(groups).tolist(),
                  test_init_indices=np.unique(s["init_index"]).tolist(),
                  target_state_inversions=0, min_motion_m=MIN_MOTION_M,
                  confidence_interval="2000 whole-episode bootstrap resamples; unavailable for one episode",
                  metrics=rows, by_direction=by_direction)
    (out / "report.json").write_text(json.dumps(_finite(report), indent=2, allow_nan=False) + "\n")
    md = ["# Frozen direction noise transfer", "",
          f"- Source probe: `{meta['training']['source']}`",
          f"- Source SHA256: `{meta['training']['source_sha256']}`",
          f"- Frozen templates: `{meta['training']['reference']}`; `{meta['training']['aggregation']}`",
          f"- Task: `{meta['task']}`; same training/test task: {meta['same_task']}",
          f"- Test: {report['states']} states, {report['episodes']} episodes, {report['cases']} cases",
          f"- Elapsed: {report['elapsed_s'] / 60:.2f} minutes",
          "- Target-state inversions: **0**",
          f"- Held-out init indices: {report['test_init_indices']}",
          "- Test rollouts follow the base policy; all branches start from the same snapshot.",
          "- Hit = dominant signed displacement axis matches the request, with motion >0.1 mm.",
          "- Random control matches the correct template's L2 norm; shuffled control rotates direction labels.",
          "- Naive control (when present) pushes only the noise dims aligned with the asked action dims, "
          "scaled to the template's norm on those dims: no inversion at all.",
          "- Confidence intervals resample whole episodes; one episode is a smoke test only.", "",
          "| Method | Alpha | Cases | Direction hit | Projected cm | Relative to direct | Action align cos | Action MSE |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        rel = row["relative_to_direct"]
        rel_label = f"{rel:.3f}" if rel is not None else "undefined"
        md.append(f"| {row['editor']} | {row['alpha']:g} | {row['n']} | {row['hit_rate']:.1%} | "
                  f"{row['projection_cm']:.3f} | {rel_label} | {row['action_align_cos']:.3f} | "
                  f"{row['action_mse']:.3e} |")
    md += ["", "## Per direction", "",
           "Action align cos = cosine between the mean executed-step action change (vs. baseline) and the "
           "requested 7-D direction; 1 = the decoded actions move exactly that way.", "",
           "| Arm | Direction | Group | Cases | Hit | Action align cos | Action proj |",
           "|---|---|---|---:|---:|---:|---:|"]
    for r in by_direction:
        md.append(f"| {r['editor']} | {r['direction']} | {r['group']} | {r['n']} | {r['hit_rate']:.1%} | "
                  f"{r['action_align_cos']:.3f} | {r['action_proj']:.3f} |")
    md += ["", "## Interpretation", "",
           "Transfer substantially outperforming the shuffled and random controls supports usable direction "
           "noise transfer within these test states. Relative projection near 1 approaches the direct-action "
           "reference. Task completion and transfer to other tasks are separate measurements.",
           "Frozen means use only the source probe. No test displacement, reference action, or test noise "
           "is used to fit, scale, select, or update a template."]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    if plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        editors = [e for e in EDITORS if any(r["editor"] == e for r in rows)]  # old runs lack "naive"
        x = np.arange(len(editors))
        width = .8 / len(meta["alphas"])
        for j, alpha in enumerate(meta["alphas"]):
            selected = [next(r for r in rows if r["editor"] == e and r["alpha"] == alpha) for e in editors]
            position = x - .4 + width * (j + .5)
            for ax, field, ci_field, factor in [(axes[0], "hit_rate", "hit_ci95", 100),
                                                (axes[1], "projection_cm", "projection_cm_ci95", 1)]:
                heights = np.array([r[field] for r in selected]) * factor
                ax.bar(position, heights, width, label=f"alpha={alpha:g}")
                if all(r[ci_field] is not None for r in selected):
                    ci = np.array([r[ci_field] for r in selected]).T * factor
                    ax.errorbar(position, heights, yerr=np.maximum(0, [heights - ci[0], ci[1] - heights]),
                                fmt="none", ecolor="black", capsize=3)
        for ax in axes:
            ax.set_xticks(x)
            ax.set_xticklabels(editors, rotation=15)
            ax.legend()
        axes[0].set_ylim(0, 105)
        axes[0].set_ylabel("Direction hit rate [%]")
        axes[1].set_ylabel("Projection onto requested direction [cm]")
        fig.suptitle(f"Frozen noise transfer: {report['states']} unseen states / {report['episodes']} episodes")
        fig.tight_layout()
        fig.savefig(out / "01_transfer_control.png", dpi=150)
        plt.close(fig)
        panels = [e for e in ("transfer", "naive", "shuffled", "random") if e in editors]
        fig, axes = plt.subplots(1, len(panels), figsize=(4.7 * len(panels), 4))
        for ax, editor in zip(axes, panels):
            matrix = np.zeros((6, 7))
            for i in np.flatnonzero((c["editor"] == editor) & np.isin(c["direction"], CANONICAL)):
                row = CANONICAL.index(str(c["direction"][i]))
                col = int(chosen[i]) if norm[i] > MIN_MOTION_M else 6
                matrix[row, col] += 1
            matrix /= np.maximum(matrix.sum(axis=1, keepdims=True), 1)
            im = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
            ax.set_xticks(range(7), [*CANONICAL, "still"])
            ax.set_yticks(range(6), CANONICAL)
            ax.set_xlabel("Observed direction")
            ax.set_title(editor)
        axes[0].set_ylabel("Requested direction")
        fig.colorbar(im, ax=axes.ravel().tolist(), label="Fraction", shrink=.8)
        fig.savefig(out / "02_direction_confusion.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    print("\n".join(md))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transfer")
    parser.add_argument("--no-plots", action="store_true")
    cli = parser.parse_args()
    analyze(cli.transfer, plots=not cli.no_plots)
