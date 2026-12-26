"""chunk_horizon: what the H-step noise chunk can express, and which k to execute / analyze.

5a  Different things in one chunk. Segmented prompts such as "+x>+z" (rows
    0..S-1 get +x, rows S.. get +z) are inverted and decoded. Per segment:
      action   cosine of the decoded action change (vs. base) with each segment's direction
      robot    executed end-effector motion inside the segment (from per-step trajectories)
      noise    cosine of dz rows in the segment with the single-direction dz of that part
    The chunk "does different things" if each segment follows its own direction.

5b  Which k to execute. Branches run K steps open loop with per-step
    trajectories, so displacement after every k <= K is known. Per k: hit rate,
    projection onto the asked direction, sideways drift, and how closely the
    inverted chunk still matches the prompt at chunk row k. Optional baseline
    eval.json files (baseline success at different --exec-steps) are tabulated too.

5c  Which k to analyze in noise space. dz[:k] (first k chunk rows, action dims)
    for each k: cross-state cosine of the same direction and leave-one-episode-out
    nearest-centroid accuracy. The smallest k reaching the plateau is how many
    rows "view as an element action".

Usage: python -m experiments.noise_action_map.chunk_horizon.analyze PROBE.npz --out DIR
         [--ks 1,2,5,10,20,50] [--eval runs/noise_action_map/chunk_horizon/eval_k1 runs/noise_action_map/chunk_horizon/eval_k5 ...]
"""

import argparse
import json
from pathlib import Path

import numpy as np

from rid import noise_analysis as na
from rid.directions import CANONICAL, action_vector, direction_vector, segment_rows


def _cos(a, b):
    na_, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na_ * nb)) if na_ > 1e-9 and nb > 1e-9 else 0.0


def part_5a(s, c, meta, editors, deltas_by_editor):
    seg_steps = int(meta["args"].get("segment_steps", 5))
    H = int(meta["H"])
    segmented = [d for d in meta["directions"] if ">" in d]
    rows = []
    for editor in editors:
        deltas = deltas_by_editor.get(editor, {})
        for d in segmented:
            parts = segment_rows(d, H, seg_steps)
            for i in np.flatnonzero((c["editor"] == editor) & (c["direction"] == d)):
                si, a = int(c["state_idx"][i]), float(c["alpha"][i])
                change = c["actions"][i] - s["base_env"][si]
                e = c["traj"][i][:, :3] - s["base_traj"][si][:, :3] if "traj" in c else None
                for j, (part, start, stop) in enumerate(parts):
                    own = action_vector(part)
                    others = [action_vector(p) for p, *_ in parts if p != part]
                    r = dict(editor=editor, direction=d, segment=j, part=part, start=start, stop=stop,
                             action_cos_own=_cos(change[start:stop].mean(0), own),
                             action_cos_other=float(np.mean([_cos(change[start:stop].mean(0), o) for o in others]))
                             if others else np.nan)
                    if e is not None and start < len(e) and np.isfinite(e).all():
                        end = min(stop, len(e))
                        motion = e[end - 1] - (e[start - 1] if start > 0 else 0)
                        unit = direction_vector(part)
                        r.update(robot_proj_cm=100 * float(motion @ unit),
                                 robot_cos_own=_cos(motion, unit),
                                 robot_hit=float(CANONICAL[int(np.argmax(np.stack([direction_vector(x) for x in CANONICAL]) @ motion))] == part)
                                 if part in CANONICAL and np.linalg.norm(motion) > 1e-4 else 0.0)
                    key_seg, key_single = (si, d, a), (si, part, a)
                    if key_seg in deltas and key_single in deltas:
                        r["noise_cos_with_single"] = _cos(deltas[key_seg][start:stop, :7].ravel(),
                                                          deltas[key_single][start:stop, :7].ravel())
                        other_single = [(si, p, a) for p, *_ in parts if p != part and (si, p, a) in deltas]
                        if other_single:
                            r["noise_cos_with_other"] = float(np.mean(
                                [_cos(deltas[key_seg][start:stop, :7].ravel(), deltas[k][start:stop, :7].ravel())
                                 for k in other_single]))
                    rows.append(r)
    return rows


def part_5b(s, c, meta, editors):
    if "traj" not in c:
        return [], []
    K = c["traj"].shape[1]
    units = np.stack([direction_vector(x) for x in CANONICAL])
    rows = []
    for editor in editors:
        for d in [x for x in meta["directions"] if x in CANONICAL]:
            idx = np.flatnonzero((c["editor"] == editor) & (c["direction"] == d))
            if not len(idx):
                continue
            e = np.stack([c["traj"][i][:, :3] - s["base_traj"][int(c["state_idx"][i])][:, :3] for i in idx])
            unit = direction_vector(d)
            for k in range(1, K + 1):
                disp = e[:, k - 1]
                ok = np.isfinite(disp).all(axis=1)
                if not ok.any():
                    continue
                disp = disp[ok]
                proj = disp @ unit
                perp = np.linalg.norm(disp - proj[:, None] * unit, axis=1)
                hit = (np.linalg.norm(disp, axis=1) > 1e-4) & (np.asarray(CANONICAL)[np.argmax(disp @ units.T, 1)] == d)
                rows.append(dict(editor=editor, direction=d, k=k, n=int(ok.sum()), hit_rate=float(hit.mean()),
                                 proj_cm=100 * float(proj.mean()), perp_cm=100 * float(perp.mean())))
    # prompt fidelity by chunk row: how well the inverted chunk still matches the prompt at row k
    fidelity = []
    for editor in editors:
        idx = np.flatnonzero((c["editor"] == editor) & (c["direction"] != "none") & np.isfinite(c["recon_mse"]))
        if len(idx):
            err = np.stack([np.linalg.norm(c["actions"][i] - c["ref"][i], axis=1)
                            / np.maximum(np.linalg.norm(c["ref"][i], axis=1), 1e-9) for i in idx])
            fidelity.append(dict(editor=editor, diff_rate_by_row=err.mean(0).tolist()))
    return rows, fidelity


def part_5c(s, deltas_by_editor, ks, dims):
    rows = []
    for editor, deltas in deltas_by_editor.items():
        keys = [k for k in deltas if ">" not in k[1]]
        if not keys:
            continue
        labels = np.array([k[1] for k in keys])
        states = np.array([k[0] for k in keys])
        groups = s["episode_seed"][states]
        names = sorted(set(labels.tolist()))
        H = deltas[keys[0]].shape[0]
        for k in [k for k in ks if k <= H]:
            X = np.stack([na.view(deltas[kk], dims, k=k) for kk in keys])
            M = na.cross_state_cosine(X, labels, states, names)
            acc, chance = na.nearest_centroid_accuracy(X, labels, groups)
            rows.append(dict(editor=editor, k=k, same_dir_cos=float(np.nanmean(np.diag(M))),
                             other_dir_cos=float(np.nanmean(M[~np.eye(len(names), dtype=bool)])),
                             accuracy=acc, chance=chance))
    return rows


def eval_table(paths):
    out = []
    for p in paths:
        f = Path(p) / "eval.json" if Path(p).is_dir() else Path(p)
        r = json.loads(f.read_text())
        for t in r["tasks"]:
            out.append(dict(source=str(f), exec_steps=r["exec_steps"], task_id=t["task_id"],
                            success_rate=t["success_rate"], episodes=len(t["episodes"]),
                            mean_steps=float(np.mean([e["steps"] for e in t["episodes"]]))))
    return sorted(out, key=lambda x: (x["task_id"], x["exec_steps"]))


def analyze(probe, out, ks=(1, 2, 5, 10, 20, 50), dims="act", evals=()):
    s, c, _, meta = na.load_probe(probe)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    inv = na.inversion_editors(meta)
    editors = ["direct", *inv]
    deltas = {e: na.noise_deltas(c, e) for e in inv}
    r5a = part_5a(s, c, meta, editors, deltas)
    r5b, fidelity = part_5b(s, c, meta, editors)
    r5c = part_5c(s, deltas, ks, dims)
    r0 = eval_table(evals)
    f = lambda v, fmt=".3f": "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else format(v, fmt)
    md = ["# chunk_horizon: chunk horizon\n", f"Probe: `{probe}`  states: {len(s['t'])}  H={meta['H']}  "
          f"executed per branch K={meta.get('exec_steps')}  rollout advance={meta.get('advance_steps')}  "
          f"segment length={meta['args'].get('segment_steps')}\n"]

    md += ["## 5a. Different things in one chunk (segmented prompts)\n",
           "own = cosine with this segment's direction; other = with the other segment's direction. "
           "A chunk does different things when own >> other for every segment.\n",
           "| Editor | Prompt | Segment | Rows | Action cos own | other | Robot cm along own | Robot hit | "
           "Noise cos with single own | other |", "|---|---|---|---|---:|---:|---:|---:|---:|---:|"]
    groups5a = {}
    for r in r5a:
        groups5a.setdefault((r["editor"], r["direction"], r["segment"]), []).append(r)
    summary5a = []
    for (editor, d, j), rs in groups5a.items():
        m = lambda key: float(np.nanmean([x.get(key, np.nan) for x in rs])) if any(key in x for x in rs) else None
        row = dict(editor=editor, direction=d, segment=j, part=rs[0]["part"], rows=f"{rs[0]['start']}-{rs[0]['stop'] - 1}",
                   n=len(rs), action_cos_own=m("action_cos_own"), action_cos_other=m("action_cos_other"),
                   robot_proj_cm=m("robot_proj_cm"), robot_hit=m("robot_hit"),
                   noise_cos_own=m("noise_cos_with_single"), noise_cos_other=m("noise_cos_with_other"))
        summary5a.append(row)
        md.append(f"| {editor} | {d} | {j}: {row['part']} | {row['rows']} | {f(row['action_cos_own'])} | "
                  f"{f(row['action_cos_other'])} | {f(row['robot_proj_cm'], '.2f')} | {f(row['robot_hit'], '.0%')} | "
                  f"{f(row['noise_cos_own'])} | {f(row['noise_cos_other'])} |")
    if not r5a:
        md.append("(no segmented directions in this probe)")
    rows_beyond = [r for r in summary5a if r["robot_proj_cm"] is None]
    if rows_beyond:
        md.append("\nSegments beyond the executed steps have no robot numbers; raise --exec-steps to see them.")

    md += ["\n## 5b. Which k to execute\n",
           "Displacement of the edited branch relative to the base branch after k executed steps "
           "(same start state, open loop). Steering grows with k, but so does drift and the time "
           "without new observations.\n"]
    ks_show = [k for k in ks if any(r["k"] == k for r in r5b)]
    if r5b:
        md += ["| Editor | k | Hit | Along asked [cm] | Sideways [cm] | cm per step |", "|---|---:|---:|---:|---:|---:|"]
        for editor in editors:
            for k in ks_show:
                sel = [r for r in r5b if r["editor"] == editor and r["k"] == k]
                if sel:
                    hit = np.mean([r["hit_rate"] for r in sel]); proj = np.mean([r["proj_cm"] for r in sel])
                    perp = np.mean([r["perp_cm"] for r in sel])
                    md.append(f"| {editor} | {k} | {hit:.0%} | {proj:.2f} | {perp:.2f} | {proj / k:.3f} |")
    else:
        md.append("(no per-step trajectories: probe ran with --no-exec)")
    if fidelity:
        md += ["\nInverted chunk vs prompt, difference rate ||a_k - ref_k|| / ||ref_k|| at chunk row k:\n",
               "| Editor | " + " | ".join(f"row {k}" for k in ks if k <= meta["H"]) + " |",
               "|---|" + "---:|" * len([k for k in ks if k <= meta["H"]])]
        for fr in fidelity:
            md.append(f"| {fr['editor']} | " + " | ".join(f"{fr['diff_rate_by_row'][k - 1]:.1%}"
                                                         for k in ks if k <= meta["H"]) + " |")
    if r0:
        md += ["\nBaseline success vs executed steps per chunk (baseline evaluations):\n",
               "| Task | k (exec steps) | Success | Episodes | Mean env steps |", "|---:|---:|---:|---:|---:|"]
        md += [f"| {r['task_id']} | {r['exec_steps']} | {r['success_rate']:.0%} | {r['episodes']} | {r['mean_steps']:.0f} |"
               for r in r0]

    md += ["\n## 5c. Which k to analyze in noise space\n",
           f"dz[:k] with dims={dims}. Same-direction cross-state cosine and leave-one-episode-out "
           "nearest-centroid accuracy; pick the smallest k at the plateau.\n",
           "| Editor | k | same-dir cos | other-dir cos | accuracy | chance |", "|---|---:|---:|---:|---:|---:|"]
    md += [f"| {r['editor']} | {r['k']} | {r['same_dir_cos']:.3f} | {r['other_dir_cos']:.3f} | "
           f"{f(r['accuracy'], '.1%')} | {r['chance']:.1%} |" for r in r5c]

    report = dict(probe=str(probe), part_5a=summary5a, part_5b=r5b, fidelity=fidelity, part_5c=r5c, eval=r0)
    (out / "chunk_horizon.json").write_text(json.dumps(report, indent=2, default=lambda v: None) + "\n")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    plt = na.matplotlib_or_none()
    if plt is not None and (r5b or r5c):
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
        for editor in editors:
            sel = [r for r in r5b if r["editor"] == editor]
            if sel:
                K = max(r["k"] for r in sel)
                kk = np.arange(1, K + 1)
                axes[0].plot(kk, [np.mean([r["hit_rate"] for r in sel if r["k"] == k]) for k in kk], label=editor)
                axes[1].plot(kk, [np.mean([r["proj_cm"] for r in sel if r["k"] == k]) for k in kk], label=f"{editor} along")
                axes[1].plot(kk, [np.mean([r["perp_cm"] for r in sel if r["k"] == k]) for k in kk], "--", label=f"{editor} sideways")
            sel = [r for r in r5c if r["editor"] == editor]
            if sel:
                axes[2].plot([r["k"] for r in sel], [r["accuracy"] for r in sel], "o-", label=f"{editor} accuracy")
                axes[2].plot([r["k"] for r in sel], [r["same_dir_cos"] for r in sel], "s--", label=f"{editor} same-dir cos")
        axes[0].set(xlabel="k executed steps", ylabel="hit rate", title="5b: direction hit vs k", ylim=(0, 1.05))
        axes[1].set(xlabel="k executed steps", ylabel="cm", title="5b: displacement vs k")
        axes[2].set(xlabel="k chunk rows in dz", title="5c: noise-space separability vs k", xscale="log")
        for ax in axes:
            ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(out / "01_k_curves.png", dpi=140); plt.close(fig)
    print("\n".join(md))
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("probe")
    p.add_argument("--out", required=True)
    p.add_argument("--ks", default="1,2,5,10,20,50")
    p.add_argument("--dims", choices=["act", "all"], default="act")
    p.add_argument("--eval", nargs="*", default=[], help="baseline output dirs (eval.json) run at different --exec-steps")
    a = p.parse_args(argv)
    analyze(a.probe, a.out, [int(k) for k in a.ks.split(",")], a.dims, a.eval)


if __name__ == "__main__":
    main()
