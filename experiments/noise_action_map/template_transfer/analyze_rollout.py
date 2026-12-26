"""template_transfer (closed loop) analysis: smooth drift, stall at an offset, or stop-and-go steps?

For translation directions, s(t) = end-effector position projected on the asked axis.
  offset(t)      s_arm(t) - s_arm(0): how far the hand went along the axis
  late/early     drift speed in the last third of the steering window / first third
                 ~1 steady drift; ~0 the policy stops at an offset (equilibrium with pi0's pull back)
  chunk CV       std / mean of the along-axis progress per re-plan chunk; high = stop-and-go
  pause share    share of chunks whose progress is < 20% of the median chunk: visible "stops"
  in-chunk       mean along-axis speed at step k of a chunk (k = 0..K-1): front-loaded pushes show
                 a decaying profile, i.e. a step pattern at the re-plan rate
NumPy + Matplotlib.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from rid.directions import direction_vector, group_of


def load(path):
    with np.load(path, allow_pickle=False) as a:
        data = {k: a[k] for k in a.files if k != "meta_json"}
        meta = json.loads(str(a["meta_json"]))
    return data, meta


def along(traj, direction):
    pos = traj[:, :3].astype(float)
    return (pos - pos[0]) @ direction_vector(direction)


def pattern(s, k, start, stop):
    """Metrics of one along-axis series s (per step) inside the steering window [start, stop)."""
    s = s[np.isfinite(s)]
    stop = min(stop, len(s))
    if stop - start < 3 * k:
        return None
    w = s[start:stop]
    n_chunks = len(w) // k
    chunk_ends = w[k - 1:n_chunks * k:k]
    progress = np.diff(np.concatenate([[w[0]], chunk_ends]))
    third = max(1, len(w) // 3)
    early = (w[third - 1] - w[0]) / third
    late = (w[-1] - w[-third]) / third
    med = np.median(progress)
    steps = np.diff(w[:n_chunks * k]).reshape(-1)
    in_chunk = np.full(k, np.nan)
    if n_chunks:
        v = np.diff(np.concatenate([[w[0]], w[:n_chunks * k]])).reshape(n_chunks, k)
        in_chunk = v.mean(axis=0)
    return dict(total_cm=float((w[-1] - w[0]) * 100), early_cm_per_step=float(early * 100),
                late_cm_per_step=float(late * 100),
                late_over_early=float(late / early) if abs(early) > 1e-6 else None,
                chunk_cv=float(progress.std() / abs(progress.mean())) if abs(progress.mean()) > 1e-6 else None,
                pause_share=float(np.mean(progress < 0.2 * med)) if med > 0 else None,
                in_chunk_cm=(in_chunk * 100).tolist(), step_count=int(len(steps)))


def analyze(path, plots=True):
    path = Path(path)
    data, meta = load(path)
    out = path.parent
    k = int(meta["args"]["exec_steps"])
    start = int(meta["args"]["steer_from"])
    stop = int(min(meta["args"]["steer_until"], meta["args"]["max_t"]))
    rows = []
    for i in range(len(data["arm"])):
        arm, direction, seed = str(data["arm"][i]), str(data["direction"][i]), int(data["seed"][i])
        directions = ([direction] if direction != "none" else
                      sorted({str(d) for d in data["direction"] if d != "none"}))
        for d in directions:
            if group_of(d) != "translation":
                continue
            m = pattern(along(data["traj"][i], d), k, start, stop)
            rows.append(dict(seed=seed, arm=arm, direction=d, success=bool(data["success"][i]),
                             steps=int(data["steps"][i]), **(m or {})))
    success = {}
    for i in range(len(data["arm"])):
        key = (str(data["arm"][i]), str(data["direction"][i]))
        success.setdefault(key, []).append(bool(data["success"][i]))
    report = dict(rollouts=str(path), task=meta["task"], prompt=meta["prompt"], same_task=meta["same_task"],
                  exec_steps=k, steer_window=[start, stop], alpha=meta["args"]["alpha"], rows=rows,
                  success={f"{a}|{d}": float(np.mean(v)) for (a, d), v in success.items()})
    (out / "rollouts.json").write_text(json.dumps(report, indent=2) + "\n")
    f = lambda v, fmt=".2f": "n/a" if v is None else format(v, fmt)
    md = ["# template_transfer (closed loop): closed-loop steered rollouts", "",
          f"- Task: `{meta['task']}` (\"{meta['prompt']}\"); same task as the templates: {meta['same_task']}",
          f"- alpha={meta['args']['alpha']}, re-plan every {k} steps, steering for t in [{start}, {stop}), "
          f"episodes {sorted({int(s) for s in data['seed']})}",
          "- GIFs: `ep<seed>_<direction>_<arms>.gif`, panels left to right in the arm order.", "",
          "## Success rate", "", "| Arm | Direction | Success |", "|---|---|---:|"]
    for (a, d), v in sorted(success.items()):
        md.append(f"| {a} | {d} | {np.mean(v):.0%} ({sum(v)}/{len(v)}) |")
    md += ["", "## Motion along the asked axis (mean over episodes)", "",
           "late/early ~1: keeps drifting; ~0: stops at an offset. chunk CV high or pause share high: "
           "stop-and-go. Baseline rows project pi0's own motion on the same axis for reference.", "",
           "| Direction | Arm | total cm | early cm/step | late cm/step | late/early | chunk CV | pause share |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    groups = {}
    for r in rows:
        if "total_cm" in r:
            groups.setdefault((r["direction"], r["arm"]), []).append(r)
    mean = lambda rs, key: (float(np.mean([r[key] for r in rs if r.get(key) is not None]))
                            if any(r.get(key) is not None for r in rs) else None)
    for (d, a), rs in sorted(groups.items()):
        md.append(f"| {d} | {a} | {f(mean(rs, 'total_cm'), '.1f')} | {f(mean(rs, 'early_cm_per_step'), '.3f')} | "
                  f"{f(mean(rs, 'late_cm_per_step'), '.3f')} | {f(mean(rs, 'late_over_early'))} | "
                  f"{f(mean(rs, 'chunk_cv'))} | {f(mean(rs, 'pause_share'), '.0%')} |")
    md += ["", "## Within-chunk speed profile along the axis (cm/step at chunk step 0..K-1)", "",
           "| Direction | Arm | " + " | ".join(str(i) for i in range(k)) + " |", "|---|---|" + "---:|" * k]
    for (d, a), rs in sorted(groups.items()):
        prof = np.nanmean([r["in_chunk_cm"] for r in rs], axis=0)
        md.append(f"| {d} | {a} | " + " | ".join(f"{v:.3f}" for v in prof) + " |")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    if plots and groups:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        dirs = sorted({d for d, _ in groups})
        arms = [a for a in meta["arms"]]
        colors = dict(baseline="grey", direct="black", transfer="tab:blue", naive="tab:orange")
        fig, axes = plt.subplots(2, len(dirs), figsize=(6.5 * len(dirs), 8.5), squeeze=False)
        for j, d in enumerate(dirs):
            ax, top = axes[0, j], axes[1, j]
            for i in range(len(data["arm"])):
                a, dd = str(data["arm"][i]), str(data["direction"][i])
                if dd not in (d, "none"):
                    continue
                traj = data["traj"][i]
                ok = np.isfinite(traj[:, 0])
                s = along(traj[ok], d) * 100
                ax.plot(np.arange(len(s)), s, color=colors.get(a), alpha=.8,
                        label=a if int(data["seed"][i]) == int(data["seed"][0]) else None)
                top.plot(traj[ok, 0] * 100, traj[ok, 1] * 100, color=colors.get(a), alpha=.8)
                top.plot(traj[ok, 0][:1] * 100, traj[ok, 1][:1] * 100, "o", color=colors.get(a))
            for x in range(0, int(meta["args"]["max_t"]), k):
                ax.axvline(x, color="lightgrey", lw=.5, zorder=0)
            ax.axvspan(start, min(stop, meta["args"]["max_t"]), color="tab:green", alpha=.05)
            ax.set_title(f"{d}: position along the asked axis")
            ax.set_xlabel("env step (grey lines = re-plans)")
            ax.set_ylabel("cm from start")
            ax.legend(fontsize=8)
            top.set_title(f"{d}: top view (x, y), dots = start")
            top.set_xlabel("x [cm]")
            top.set_ylabel("y [cm]")
            top.set_aspect("equal", adjustable="datalim")
        fig.suptitle(f"{meta['task']}: closed-loop steering, alpha={meta['args']['alpha']}")
        fig.tight_layout()
        fig.savefig(out / "01_trajectories.png", dpi=130)
        plt.close(fig)
    print("\n".join(md))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollouts")
    parser.add_argument("--no-plots", action="store_true")
    cli = parser.parse_args()
    analyze(cli.rollouts, plots=not cli.no_plots)
