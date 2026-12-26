"""grasp_words Phase 1 report (CPU only): does a grasp-mode modifier in the prompt change the policy's grasp?

Reads the raw data written by prompt_test.py (one run directory per model) and writes summary.md / summary.json.

Open loop (same states, same K noises for every prompt; first E = min(H, 10) rows of each chunk):
  sensitivity  mean_k |A_p(z_k) - A_base(z_k)|_F / mean_{k != k'} |A_base(z_k) - A_base(z_k')|_F
               prompt effect relative to the spread pi0 itself produces from different noises (0 = ignored)
  features     nominal OSC targets (5 cm / 0.5 rad per action unit), integrated over the E rows:
               tilt_change  predicted change of the approach-axis tilt (deg; side grasps need ~ +90)
               vert_frac    |dz| / |d xyz|      (top approach ~ 1, lateral / side approach ~ 0 near the object)
               toward       horizontal motion toward the target object (cm), sideways = perpendicular |.|
               close        share of rows with the gripper closing
  Paired differences vs the base prompt (same noise) averaged per state; mean and standard error over states.
Closed loop: grasp-mode label of the first grasp (grasp.classify), lifted object, natural spread of the
predicted tilt change over all K samples decoded at every re-plan.

Usage: python -m experiments.language.grasp_words.analyze_prompt RUN_DIR [RUN_DIR ...] --out DIR
"""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from experiments.language.grasp_words import grasp as G

E_MAX = 10
FEATURES = ("tilt_change", "vert_frac", "toward", "sideways", "close")
GROUPS = {"top": ("top_1", "top_2", "top_3"), "side": ("side_1", "side_2", "side_3"),
          "control": ("ctl_blue", "ctl_careful")}
LABELS = ("top", "lateral", "oblique", "side", "none")


def chunk_features(A, R_now, calib, hand_cm, target_cm):
    """A (E, 7) env actions; R_now obs-quat rotation; hand / target positions (cm)."""
    R = R_now.copy()
    for a in A:
        R = G.rot(a[3:6], np.linalg.norm(a[3:6]) * G.ROT_UNIT) @ R if np.linalg.norm(a[3:6]) > 1e-9 else R
    d = A[:, :3].sum(0) * G.POS_UNIT * 100
    to = (target_cm - hand_cm)[:2]
    to = to / (np.linalg.norm(to) + 1e-9)
    return dict(tilt_change=G.tilt_deg(R, calib) - G.tilt_deg(R_now, calib),
                vert_frac=float(abs(d[2]) / (np.linalg.norm(d) + 1e-9)),
                toward=float(d[:2] @ to), sideways=float(abs(d[0] * to[1] - d[1] * to[0])),
                close=float((A[:, 6] > 0).mean()))


def mean_se(x):
    x = np.asarray([v for v in x if np.isfinite(v)], np.float64)
    if len(x) == 0:
        return float("nan"), float("nan")
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


def open_loop(path):
    """Per prompt: sensitivity per state and paired feature differences vs base per state."""
    d = np.load(path, allow_pickle=False)
    prompts = [str(p) for p in d["prompt_keys"]]
    A = d["actions"]                                   # (S, P, K, H, 7)
    S, P, K, H, _ = A.shape
    E = min(H, E_MAX)
    b = prompts.index("base")
    feats = np.zeros((S, P, K, len(FEATURES)))
    for s in range(S):
        R = G.quat_to_mat(d["quat"][s])
        calib = tuple(d["calib"][s])
        calib = (int(calib[0]), float(calib[1]))
        for p in range(P):
            for k in range(K):
                f = chunk_features(A[s, p, k, :E], R, calib, d["hand_cm"][s], d["target_cm"][s])
                feats[s, p, k] = [f[n] for n in FEATURES]
    out = {}
    pair = lambda X, i, j: np.linalg.norm((X[i] - X[j]).reshape(-1))
    for p, key in enumerate(prompts):
        sens = []
        for s in range(S):
            num = np.mean([pair(A[s, :, :, :E], (p, k), (b, k)) for k in range(K)])
            den = np.mean([pair(A[s, b, :, :E], i, j) for i in range(K) for j in range(K) if i != j])
            sens.append(num / den if den > 1e-9 else np.nan)
        diff = (feats[:, p] - feats[:, b]).mean(1)      # (S, F): per state, averaged over the K shared noises
        out[key] = dict(sensitivity=float(np.nanmedian(sens)), sensitivity_mean=float(np.nanmean(sens)),
                        diff={n: mean_se(diff[:, i]) for i, n in enumerate(FEATURES)},
                        level={n: float(feats[:, p, :, i].mean()) for i, n in enumerate(FEATURES)})
    # side vs top (paired over phrasings i and the shared noises)
    tops = [prompts.index(k) for k in GROUPS["top"] if k in prompts]
    sides = [prompts.index(k) for k in GROUPS["side"] if k in prompts]
    if tops and sides:
        diff = (feats[:, sides].mean(1) - feats[:, tops].mean(1)).mean(1)
        out["side-top"] = dict(diff={n: mean_se(diff[:, i]) for i, n in enumerate(FEATURES)})
    return out, dict(states=S, noises=K, H=H, E=E, prompts=[str(x) for x in d["prompts"]])


def closed_loop(task_dir):
    recs = [json.loads(line) for line in open(task_dir / "closed.jsonl")] if (task_dir / "closed.jsonl").exists() else []
    out = {}
    for r in recs:
        o = out.setdefault(r["prompt_key"], dict(n=0, labels=Counter(), lifted_target=0, lifted_other=0, tilts=[],
                                                  tilt_change=[]))
        o["n"] += 1
        o["labels"][r["classify"]["label"]] += 1
        if r["lifted"] == r["target"]:
            o["lifted_target"] += 1
        elif r["lifted"] not in (None, "none"):
            o["lifted_other"] += 1
        if r["classify"]["tilt_deg"] is not None:
            o["tilts"].append(r["classify"]["tilt_deg"])
        f = task_dir / f"closed_{r['prompt_key']}_ep{r['seed']}.npz"
        if f.exists():
            d = np.load(f, allow_pickle=False)
            calib = (int(d["calib"][0]), float(d["calib"][1]))
            E = d["chunks"].shape[2]
            for i in range(d["chunks"].shape[0]):
                R = G.quat_to_mat(d["replan_state"][i, 3:7])
                for k in range(d["chunks"].shape[1]):
                    o["tilt_change"].append(chunk_features(d["chunks"][i, k, :E], R, calib,
                                                           d["replan_state"][i, :3] * 100,
                                                           d["target_cm"][i])["tilt_change"])
    return out


def report(run_dirs):
    md = ["# grasp_words Phase 1: does a grasp-mode modifier in the prompt change the grasp?", ""]
    summary = {}
    for run in run_dirs:
        run = Path(run)
        meta = json.loads((run / "meta.json").read_text()) if (run / "meta.json").exists() else {}
        model = meta.get("model", run.name)
        md += [f"## Model: {model}", ""]
        for task_dir in sorted(p for p in run.iterdir() if p.is_dir() and (p / "task.json").exists()):
            task = json.loads((task_dir / "task.json").read_text())
            md += [f"### {task['suite']} {task['task_id']}: \"{task['language']}\"", ""]
            key = f"{model}/{task['suite']}_{task['task_id']}"
            summary[key] = {}
            if (task_dir / "open.npz").exists():
                ol, info = open_loop(task_dir / "open.npz")
                summary[key]["open"] = ol
                md += [f"Open loop: {info['states']} states (scripted top approach), {info['noises']} shared noises, "
                       f"first {info['E']} rows (H={info['H']}). Differences are prompt minus base prompt with the "
                       "same noise (mean ± s.e. over states).", "",
                       "| prompt | sensitivity (median) | Δ tilt change (deg) | Δ vertical fraction | Δ toward (cm) "
                       "| Δ sideways (cm) | Δ close share |", "|---|---:|---:|---:|---:|---:|---:|"]
                for pk, v in ol.items():
                    cells = " | ".join(f"{v['diff'][n][0]:+.2f} ± {v['diff'][n][1]:.2f}" for n in FEATURES)
                    sens = f"{v['sensitivity']:.2f}" if "sensitivity" in v else "-"
                    md.append(f"| {pk} | {sens} | {cells} |")
                md.append("")
            cl = closed_loop(task_dir)
            if cl:
                summary[key]["closed"] = {k: dict(n=v["n"], labels=dict(v["labels"]), lifted_target=v["lifted_target"],
                                                  lifted_other=v["lifted_other"],
                                                  tilt_change_p99=float(np.percentile(v["tilt_change"], 99))
                                                  if v["tilt_change"] else None,
                                                  tilt_change_over15=float(np.mean(np.asarray(v["tilt_change"]) > 15))
                                                  if v["tilt_change"] else None)
                                          for k, v in cl.items()}
                md += ["Closed loop: first grasp classified from the executed trajectory; natural spread = predicted "
                       "tilt change over all noises decoded at every re-plan.", "",
                       "| prompt | n | " + " | ".join(LABELS) + " | lifted target | lifted other | tilt at close "
                       "(median) | tilt change p99 (deg) | share > 15 deg |",
                       "|---|---:|" + "---:|" * len(LABELS) + "---:|---:|---:|---:|---:|"]
                for pk, v in cl.items():
                    s = summary[key]["closed"][pk]
                    p99 = "-" if s["tilt_change_p99"] is None else f"{s['tilt_change_p99']:.1f}"
                    o15 = "-" if s["tilt_change_over15"] is None else f"{s['tilt_change_over15']:.1%}"
                    tilt = f"{np.median(v['tilts']):.0f}" if v["tilts"] else "-"
                    md.append(f"| {pk} | {v['n']} | " + " | ".join(str(v["labels"].get(lab, 0)) for lab in LABELS) +
                              f" | {v['lifted_target']} | {v['lifted_other']} | {tilt} | {p99} | {o15} |")
                md.append("")
            prompts = task.get("prompts", {})
            if prompts:
                md += ["Prompts: " + "; ".join(f"`{k}` \"{p}\"" for k, p in prompts.items()), ""]
    return md, summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    md, summary = report(a.runs)
    (out / "summary.md").write_text("\n".join(md) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
