"""flow_inversion reports: compare the FRS, FlowDAgger and UniSteer inversions.

    1a  action -> noise -> action   reconstruction error and difference rate of
                                    the prompt action, plus whether the decoded
                                    chunk still moves the hand as asked
    1b  noise -> action -> noise    does inverting the policy's own chunk give
                                    back the noise it was sampled from?
    1c  unseen states               frozen direction templates built from each
                                    method's noise, applied without inversion

NumPy only; Matplotlib is used for charts when available. Usage:
    python -m experiments.noise_action_map.flow_inversion.analyze 1a --probe P --out DIR
    python -m experiments.noise_action_map.flow_inversion.analyze 1b --probe P --out DIR
    python -m experiments.noise_action_map.flow_inversion.analyze 1c --runs DIR... --out DIR
"""

import argparse
import json
from pathlib import Path

import numpy as np

from rid.analyze_transfer import cluster_interval, finite_mean
from rid.directions import NONE, action_vector
from rid.metrics import case_metrics

METHOD_LABELS = {
    "inv:frs": "FRS (reverse Euler)",
    "inv:flowdagger": "FlowDAgger (reverse Euler + per-step FP)",
    "inv:unisteer": "UniSteer (per-step fixed point)",
    "inv:euler_reverse": "euler_reverse",
    "inv:perstep_fp": "perstep_fp",
    "inv:fixed_point": "fixed_point",
}
DIMS = {"xyz": slice(0, 3), "rot": slice(3, 6), "grip": slice(6, 7)}
MIN_MOTION_M = 1e-4


def load(path):
    with np.load(path, allow_pickle=False) as d:
        groups = {p: {k[2:]: d[k] for k in d.files if k.startswith(p + "_")} for p in "scr"}
        meta = json.loads(str(d["meta_json"]))
    return groups["s"], groups["c"], groups["r"], meta


def inversion_editors(meta):
    return [e for e in meta["editors"] if e.startswith("inv:")]


def ci(values, groups):
    interval = cluster_interval(values, groups)
    return None if interval is None else [float(v) for v in interval]


def fmt(x, spec=".3e"):
    return "n/a" if x is None or not np.isfinite(x) else format(x, spec)


def fmt_ci(interval, spec=".3e"):
    return "" if interval is None else f" [{format(interval[0], spec)}, {format(interval[1], spec)}]"


def part_1a(probe, out):
    s, c, _, meta = load(probe)
    steps = int(meta.get("exec_steps", 10))
    groups = s["episode_seed"][c["state_idx"].astype(int)]
    actions, refs = c["actions"].astype(np.float64), c["ref"].astype(np.float64)
    err = actions - refs
    mse_full = np.mean(err ** 2, axis=(1, 2))
    mse_exec = np.mean(err[:, :steps] ** 2, axis=(1, 2))
    rate_full = np.linalg.norm(err, axis=(1, 2)) / np.maximum(np.linalg.norm(refs, axis=(1, 2)), 1e-12)
    rate_exec = (np.linalg.norm(err[:, :steps], axis=(1, 2))
                 / np.maximum(np.linalg.norm(refs[:, :steps], axis=(1, 2)), 1e-12))
    by_dims = {k: np.mean(err[:, :, sl] ** 2, axis=(1, 2)) for k, sl in DIMS.items()}

    # Control effect from the simulator branch (absent with --no-exec).
    has_disp = "disp" in c and np.isfinite(c["disp"]).any()
    hit = np.full(len(c["editor"]), np.nan)
    proj = np.full(len(c["editor"]), np.nan)
    if has_disp:
        for i in range(len(hit)):
            # Hand displacement scores need a translation component (direction_templates probes also hold
            # rotation / gripper directions; those keep only the reconstruction metrics).
            if c["direction"][i] != NONE and action_vector(str(c["direction"][i]))[:3].any():
                m = case_metrics(str(c["direction"][i]), float(c["alpha"][i]), c["disp"][i], steps, None)
                hit[i] = m["hit"] if np.linalg.norm(c["disp"][i]) > MIN_MOTION_M else 0.0
                proj[i] = m["proj"]
    direct = {(int(c["state_idx"][i]), str(c["direction"][i]), float(c["alpha"][i])): proj[i]
              for i in np.flatnonzero(c["editor"] == "direct")}
    relative = np.full(len(proj), np.nan)
    for i in range(len(proj)):
        d = direct.get((int(c["state_idx"][i]), str(c["direction"][i]), float(c["alpha"][i])))
        if d is not None and d > MIN_MOTION_M:
            relative[i] = proj[i] / d

    rows = []
    for editor in inversion_editors(meta):
        for subset, mask in (("none (A_base)", (c["editor"] == editor) & (c["direction"] == NONE)),
                             ("edited (A_ref)", (c["editor"] == editor) & (c["direction"] != NONE))):
            if not mask.any():
                continue
            g = groups[mask]
            row = dict(editor=editor, method=METHOD_LABELS.get(editor, editor), subset=subset,
                       n=int(mask.sum()),
                       mse_full=float(mse_full[mask].mean()), mse_full_ci95=ci(mse_full[mask], g),
                       mse_exec=float(mse_exec[mask].mean()), mse_exec_ci95=ci(mse_exec[mask], g),
                       diff_rate_full=float(rate_full[mask].mean()),
                       diff_rate_full_ci95=ci(rate_full[mask], g),
                       diff_rate_exec=float(rate_exec[mask].mean()),
                       diff_rate_exec_ci95=ci(rate_exec[mask], g),
                       mse_by_dims={k: float(v[mask].mean()) for k, v in by_dims.items()},
                       latency_ms=float(np.mean(c["latency_ms"][mask])),
                       hit_rate=finite_mean(hit[mask]), hit_ci95=ci(hit[mask], g),
                       relative_to_direct=finite_mean(relative[mask]),
                       relative_to_direct_ci95=ci(relative[mask], g))
            rows.append(row)
    direct_mask = (c["editor"] == "direct") & (c["direction"] != NONE)
    direct_hit = finite_mean(hit[direct_mask]) if direct_mask.any() else None

    out.mkdir(parents=True, exist_ok=True)
    report = dict(probe=str(probe), task=meta.get("task"), exec_steps=steps, H=meta.get("H"),
                  states=len(s["episode_seed"]), episodes=len(np.unique(s["episode_seed"])),
                  direct_hit_rate=direct_hit, rows=rows,
                  definitions=dict(
                      mse="mean over chunk steps and the 7 env action dims of (A_rec - A_ref)^2",
                      diff_rate="||A_rec - A_ref||_F / ||A_ref||_F over the chunk (7 env dims)",
                      exec="first exec_steps actions only (what is executed per branch)",
                      relative_to_direct="hand displacement along the asked direction / same for "
                                         "executing A_ref directly, paired per state",
                      ci95="2000 whole-episode bootstrap resamples"))
    (out / "action_roundtrip.json").write_text(json.dumps(report, indent=2) + "\n")
    md = ["# flow_inversion 1a: action -> noise -> action", "",
          f"- Probe: `{probe}`", f"- Task: `{meta.get('task')}`",
          f"- {report['states']} states, {report['episodes']} episodes; H={meta.get('H')}, "
          f"executed steps={steps}",
          "- MSE and difference rate compare the decoded chunk with the prompt action, 7 env dims.",
          "- `none` inverts the policy's own chunk (inversion error floor); `edited` inverts the "
          "direction-edited prompt actions.", "",
          "| Method | Subset | n | MSE (chunk) | MSE (executed) | Diff. rate (chunk) | "
          "Diff. rate (executed) | ms/inversion | Hit | Rel. to direct |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        md.append(f"| {r['method']} | {r['subset']} | {r['n']} | {fmt(r['mse_full'])} | "
                  f"{fmt(r['mse_exec'])} | {fmt(r['diff_rate_full'], '.2%')} | "
                  f"{fmt(r['diff_rate_exec'], '.2%')} | {r['latency_ms']:.1f} | "
                  f"{fmt(r['hit_rate'], '.1%') if r['hit_rate'] is not None else 'n/a'} | "
                  f"{fmt(r['relative_to_direct'], '.3f') if r['relative_to_direct'] is not None else 'n/a'} |")
    md += ["", f"Direct execution of the prompt action: hit rate "
           f"{'n/a' if direct_hit is None else format(direct_hit, '.1%')}.", "",
           "## Error by action group (edited prompt actions, MSE)", "",
           "| Method | xyz | rotation | gripper |", "|---|---:|---:|---:|"]
    for r in rows:
        if r["subset"].startswith("edited"):
            d = r["mse_by_dims"]
            md.append(f"| {r['method']} | {fmt(d['xyz'])} | {fmt(d['rot'])} | {fmt(d['grip'])} |")
    md += ["", "95% intervals (whole-episode bootstrap) are in `action_roundtrip.json`.",
           "Lower MSE / difference rate = more faithful inversion; hit rate and relative-to-direct "
           "show whether the decoded chunk keeps the requested motion."]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    _bar_chart(out / "action_diff_rate.png", rows, "diff_rate_full", "Difference rate (chunk)",
               log=True)
    print("\n".join(md))
    return report


def part_1b(probe, out):
    s, _, r, meta = load(probe)
    if not r:
        raise SystemExit(f"{probe} has no noise round-trip records (r_*); collect it with the "
                         "current rid.probe")
    groups = s["episode_seed"][r["state_idx"].astype(int)]
    fields = ("z_mse", "z_mse_act", "z_mse_pad", "z_cos", "action_mse", "latency_ms")
    rows = []
    for editor in dict.fromkeys(r["editor"].tolist()):
        mask = r["editor"] == editor
        row = dict(editor=editor, method=METHOD_LABELS.get(editor, editor), n=int(mask.sum()))
        for f in fields:
            v = r[f][mask].astype(np.float64)
            row[f] = float(v.mean())
            row[f + "_median"] = float(np.median(v))
            row[f + "_ci95"] = ci(v, groups[mask])
        rows.append(row)
    out.mkdir(parents=True, exist_ok=True)
    report = dict(probe=str(probe), task=meta.get("task"), states=len(s["episode_seed"]), rows=rows,
                  definitions=dict(
                      z_mse="mean((z' - z)^2) over all H x 32 noise entries; z' = invert(denoise(z))",
                      z_mse_act="same, first 7 noise dims (aligned with the env action dims)",
                      z_mse_pad="same, padded dims 7..31",
                      z_cos="cosine similarity between z' and z",
                      action_mse="mean((denoise(z') - denoise(z))^2) in env action space",
                      reference="E[(z - z_indep)^2] = 2 for an unrelated N(0, I) sample"))
    (out / "noise_roundtrip.json").write_text(json.dumps(report, indent=2) + "\n")
    md = ["# flow_inversion 1b: noise -> action -> noise", "",
          f"- Probe: `{probe}`", f"- Task: `{meta.get('task')}`; {report['states']} states",
          "- z ~ N(0, I) -> A = denoise(z) -> z' = invert(A); the full internal chunk is inverted "
          "(no padding edits). An unrelated N(0, I) sample would give noise MSE = 2.", "",
          "| Method | n | Noise MSE | Noise MSE (dims 0-6) | Noise MSE (pad dims) | cos(z, z') | "
          "Action MSE after re-decode | ms/inversion |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        md.append(f"| {row['method']} | {row['n']} | {fmt(row['z_mse'])}{fmt_ci(row['z_mse_ci95'])} | "
                  f"{fmt(row['z_mse_act'])} | {fmt(row['z_mse_pad'])} | {row['z_cos']:.4f} | "
                  f"{fmt(row['action_mse'])} | {row['latency_ms']:.1f} |")
    md += ["", "Noise MSE near 0 and cosine near 1 mean the inversion recovers the sampled noise, "
           "not just some noise that decodes to the same action."]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    _bar_chart(out / "noise_mse.png", [dict(r, subset="") for r in rows], "z_mse",
               "Noise round-trip MSE", log=True)
    print("\n".join(md))
    return report


def part_1c(runs, out):
    rows = []
    for run in runs:
        run = Path(run)
        report_path = run / "report.json"
        protocol = run / "protocol.json"
        if not report_path.is_file():
            print(f"[flow_inversion] skip {run}: no report.json")
            continue
        rep = json.loads(report_path.read_text())
        method = None
        if protocol.is_file():
            method = json.loads(protocol.read_text()).get("args", {}).get("method")
        method = method or rep.get("training", {}).get("method") or run.name
        for m in rep["metrics"]:
            rows.append(dict(source_method=method, label=METHOD_LABELS.get(method, method), **m))
    if not rows:
        raise SystemExit("No transfer reports found")
    out.mkdir(parents=True, exist_ok=True)
    (out / "transfer.json").write_text(json.dumps(dict(runs=[str(r) for r in runs], rows=rows), indent=2) + "\n")
    md = ["# flow_inversion 1c: generalization to unseen states (no test-state inversion)", "",
          "Templates = mean over training states of (z_direction - z_none) from each method's "
          "inverted noise; applied as z_test = z_base_test + template on held-out init states.", "",
          "| Template source | Arm | Alpha | Cases | Direction hit | Projected cm | Rel. to direct |",
          "|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        rel = r.get("relative_to_direct")
        md.append(f"| {r['label']} | {r['editor']} | {r['alpha']:g} | {r['n']} | {r['hit_rate']:.1%} | "
                  f"{r['projection_cm']:.3f} | {'n/a' if rel is None else format(rel, '.3f')} |")
    md += ["", "`transfer` should beat `shuffled` and `random` for a method's templates to generalize; "
           "`direct` executes the prompt action itself."]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def _bar_chart(path, rows, key, title, log=False):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    labels = [f"{r['editor']}\n{r.get('subset', '')}".strip() for r in rows]
    values = [r[key] for r in rows]
    fig, ax = plt.subplots(figsize=(max(5, 1.4 * len(rows)), 3.5))
    ax.bar(range(len(rows)), values, color="#4c72b0")
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels(labels, fontsize=8)
    if log and all(v > 0 for v in values):
        ax.set_yscale("log")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("part", choices=["1a", "1b", "1c"])
    p.add_argument("--probe", help="probe.npz (1a, 1b)")
    p.add_argument("--runs", nargs="+", help="transfer run directories (1c)")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    out = Path(a.out)
    if a.part in ("1a", "1b"):
        if not a.probe:
            p.error("--probe is required for 1a/1b")
        (part_1a if a.part == "1a" else part_1b)(Path(a.probe), out)
    else:
        if not a.runs:
            p.error("--runs is required for 1c")
        part_1c(a.runs, out)


if __name__ == "__main__":
    main()
