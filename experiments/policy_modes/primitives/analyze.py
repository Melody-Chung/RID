"""primitives phases 2-3: label pi0's own samples with primitives and ask whether primitives are written
in the noise.

Labels (per sample, from its decoded chunk and the true scene; horizon = first --horizon rows):
  grasp    gripper turns to close while not holding
  release  gripper turns to open while holding
  lift / lower / carry       holding, moving up / down / horizontally toward the container
  approach not holding, the horizontal distance to the target object shrinks
  descend  not holding, going down near the object (< 6 cm horizontally)
  away     moving but none of the above
  idle     hand moves < 1 cm
(Contact tasks without a container use approach / descend / away / idle and push = moving while the
articulated joint is being changed is not visible in a chunk, so they are labelled geometrically too.)

Analyses
  A  selectability: at how many states do pi0's K samples carry MORE THAN ONE primitive? (if 1, the
     primitive is fixed by the observation and noise can only select within it)
  B  local structure: PCA of the K samples' hand displacements per state; is PC1 along the mean motion
     (= "progress / speed" axis)? how big is it in cm?
  C  global primitive directions: within-state contrasts (mean z of samples with primitive p minus the
     state's mean z), pooled over states; split-half cosine consistency; leave-one-state-out
     nearest-centroid decoding of the primitive from the centred z vs chance
Writes report.md and analysis.json next to the data.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from rid.mapper import NoiseMapper, calibrate

HOLD_CM = 6.0


def load(root):
    data = []
    for tdir in sorted(Path(root).glob("*_*")):
        if not (tdir / "states.jsonl").exists():
            continue
        states = [json.loads(l) for l in open(tdir / "states.jsonl")]
        by_ep = defaultdict(list)
        for s in states:
            by_ep[(s["driver"], s["seed"])].append(s)
        for (driver, seed), sts in by_ep.items():
            f = tdir / f"{driver}_ep{seed}.npz"
            if not f.exists():
                continue
            a = np.load(f)
            z, acts = a["z"], a["actions"]
            for i, s in enumerate(sts[:len(z)]):
                data.append((s, z[i].astype(np.float32), acts[i]))
    return data


def disp(mapper, actions, h):
    m = mapper.predicted_motion(actions[:h])
    return np.array([m["x"], m["y"], m["z"]])


def label(s, actions, d, h):
    hand = np.asarray(s["hand"])
    interest = s["interest"]
    obj = np.asarray(s["objects"].get(interest[0], hand)) if interest else hand
    cont = np.asarray(s["objects"][interest[1]]) if len(interest) > 1 and interest[1] in s["objects"] else None
    holding = (s["last_grip"] or -1) > 0 and np.linalg.norm(obj - hand) < HOLD_CM
    g_now = (s["last_grip"] or -1) > 0
    g_next = actions[:h, 6].mean() > 0
    if g_next and not g_now and not holding:
        return "grasp"
    if holding and not g_next:
        return "release"
    if np.linalg.norm(d) < 1.0:
        return "idle"
    if holding:
        if d[2] > 2.0 and d[2] >= np.linalg.norm(d[:2]):
            return "lift"
        if d[2] < -2.0 and -d[2] >= np.linalg.norm(d[:2]):
            return "lower"
        if cont is not None and np.linalg.norm((cont - hand - d)[:2]) < np.linalg.norm((cont - hand)[:2]) - 1.0:
            return "carry"
        return "away"
    hdist = np.linalg.norm((obj - hand)[:2])
    if d[2] < -2.0 and hdist < 6.0 and -d[2] >= np.linalg.norm(d[:2]):
        return "descend"
    if np.linalg.norm((obj - hand - d)[:2]) < hdist - 1.0:
        return "approach"
    return "away"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("--out", default="", help="default: root")
    p.add_argument("--probe", default="rid/assets/pi0_libero_mapper.json")
    p.add_argument("--horizon", type=int, default=8)
    args = p.parse_args()
    root = Path(args.root)
    data = load(root)
    root = Path(args.out or root)
    root.mkdir(parents=True, exist_ok=True)
    mapper = NoiseMapper(calibrate(args.probe), 50, 32)
    h = args.horizon

    rows = []                     # per state
    for s, z, acts in data:
        D = np.stack([disp(mapper, a, h) for a in acts])                # (K, 3)
        labels = [label(s, a, d, h) for a, d in zip(acts, D)]
        rows.append(dict(s=s, z=z, acts=acts, D=D, labels=labels))
    n = len(rows)
    out = dict(states=n, horizon=h)

    # A: selectability
    multi = [r for r in rows if len(set(r["labels"])) > 1]
    maj = np.array([Counter(r["labels"]).most_common(1)[0][1] / len(r["labels"]) for r in rows])
    pair = Counter()
    for r in multi:
        c = Counter(r["labels"]).most_common(2)
        pair[f"{c[0][0]} vs {c[1][0]}"] += 1
    by_task = defaultdict(lambda: [0, 0])
    for r in rows:
        k = f"{r['s']['task']}/{r['s']['driver']}"
        by_task[k][0] += 1
        by_task[k][1] += len(set(r["labels"])) > 1
    lab_all = Counter(l for r in rows for l in r["labels"])
    real = []           # a real choice: minority >= 20% of samples AND the two groups move >= 2 cm apart
    for r in multi:
        (l1, c1), (l2, c2) = Counter(r["labels"]).most_common(2)
        labs = np.array(r["labels"])
        gap = float(np.linalg.norm(r["D"][labs == l1].mean(0) - r["D"][labs == l2].mean(0)))
        grip_split = abs(float((r["acts"][labs == l1, :h, 6].mean() > 0)) - float((r["acts"][labs == l2, :h, 6].mean() > 0)))
        if c2 / len(labs) >= 0.2 and (gap >= 2.0 or grip_split > 0):
            real.append(dict(task=r["s"]["task"], driver=r["s"]["driver"], seed=r["s"]["seed"], t=r["s"]["t"],
                             pair=f"{l1} vs {l2}", shares=[c1 / len(labs), c2 / len(labs)], gap_cm=gap))
    out["A_real"] = dict(count=len(real), fraction=len(real) / max(n, 1),
                         pairs=Counter(x["pair"] for x in real).most_common(8), examples=real[:20])
    out["A"] = dict(states_with_multiple_primitives=len(multi), fraction=len(multi) / max(n, 1),
                    majority_share_median=float(np.median(maj)), top_pairs=pair.most_common(8),
                    by_task_driver={k: v for k, v in by_task.items()}, label_counts=dict(lab_all))

    # B: local PCA of displacements
    pc_cos, pc_sd, pc_frac, mean_speed = [], [], [], []
    for r in rows:
        D = r["D"]
        c = D - D.mean(0)
        u, sv, vt = np.linalg.svd(c, full_matrices=False)
        var = sv ** 2
        m = D.mean(0)
        if np.linalg.norm(m) > 1.0:
            pc_cos.append(abs(float(vt[0] @ m / np.linalg.norm(m))))
        pc_sd.append(float(sv[0] / np.sqrt(len(D))))
        pc_frac.append(float(var[0] / var.sum()) if var.sum() > 0 else 0.0)
        mean_speed.append(float(np.linalg.norm(m)))
    out["B"] = dict(pc1_sd_cm_median=float(np.median(pc_sd)), pc1_sd_cm_p90=float(np.percentile(pc_sd, 90)),
                    pc1_var_fraction_median=float(np.median(pc_frac)),
                    abs_cos_pc1_vs_mean_motion_median=float(np.median(pc_cos)) if pc_cos else float("nan"),
                    share_pc1_along_motion=float(np.mean(np.array(pc_cos) > 0.8)) if pc_cos else float("nan"),
                    mean_motion_cm_median=float(np.median(mean_speed)))

    # C: global primitive directions from within-state contrasts
    feats = {"early7": lambda z: z[:h, :7].mean(0), "full": lambda z: z.reshape(-1)}
    out["C"] = {}
    for fname, f in feats.items():
        contrasts = defaultdict(list)          # label -> list of (state idx, contrast vector)
        samples = []                           # (state idx, centred feature, label)
        for i, r in enumerate(multi):
            F = np.stack([f(z) for z in r["z"]])
            Fc = F - F.mean(0)
            labs = np.array(r["labels"])
            for lab in set(r["labels"]):
                k = labs == lab
                if 2 <= k.sum() <= len(labs) - 2:
                    contrasts[lab].append((i, Fc[k].mean(0)))
            for j in range(len(labs)):
                samples.append((i, Fc[j], labs[j]))
        res = {}
        for lab, lst in contrasts.items():
            if len(lst) < 4:
                continue
            V = np.stack([v for _, v in lst])
            idx = np.random.default_rng(0).permutation(len(V))
            a, b = V[idx[: len(V) // 2]].mean(0), V[idx[len(V) // 2:]].mean(0)
            cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
            unit = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
            res[lab] = dict(states=len(V), split_half_cos=cos,
                            mean_pairwise_cos=float(((unit @ unit.T).sum() - len(V)) / max(len(V) * (len(V) - 1), 1)))
        # leave-one-state-out nearest centroid
        correct, total, chance = 0, 0, []
        if samples:
            st = np.array([s for s, _, _ in samples])
            X = np.stack([x for _, x, _ in samples])
            Y = np.array([y for _, _, y in samples])
            for i in np.unique(st):
                tr, te = st != i, st == i
                labs_te = set(Y[te])
                cents = {lab: X[tr & (Y == lab)].mean(0) for lab in labs_te if (tr & (Y == lab)).sum() >= 5}
                if len(cents) < 2:
                    continue
                for x, y in zip(X[te], Y[te]):
                    if y not in cents:
                        continue
                    pred = max(cents, key=lambda lab: x @ cents[lab] / (np.linalg.norm(cents[lab]) + 1e-9))
                    correct += pred == y
                    total += 1
                cnt = Counter(y for y in Y[te] if y in cents)
                chance.append((max(cnt.values()) / sum(cnt.values()), sum(cnt.values())))
        acc = correct / total if total else float("nan")
        base = sum(c * w for c, w in chance) / max(sum(w for _, w in chance), 1)
        out["C"][fname] = dict(directions=res, loso_accuracy=acc, majority_baseline=base, n_test=total)

    (root / "analysis.json").write_text(json.dumps(out, indent=2) + "\n")
    md = [f"# primitives: analysis ({n} states, horizon {h} steps)", "",
          "## A. Are primitives selectable by noise?",
          f"- States where pi0's samples carry more than one primitive: {len(multi)}/{n} "
          f"({out['A']['fraction'] * 100:.0f}%); median share of the majority primitive {out['A']['majority_share_median'] * 100:.0f}%",
          f"- Most common competing pairs: {out['A']['top_pairs']}",
          f"- By task/driver (states, multi): {dict(out['A']['by_task_driver'])}",
          f"- Label counts over all samples: {out['A']['label_counts']}",
          f"- REAL choices (minority >= 20% and groups >= 2 cm apart or different gripper): "
          f"{out['A_real']['count']}/{n} ({out['A_real']['fraction'] * 100:.0f}%); pairs {out['A_real']['pairs']}", "",
          "## B. Local structure of pi0's samples (hand displacement over the horizon)",
          f"- PC1 standard deviation: median {out['B']['pc1_sd_cm_median']:.2f} cm, p90 {out['B']['pc1_sd_cm_p90']:.2f} cm; "
          f"PC1 explains {out['B']['pc1_var_fraction_median'] * 100:.0f}% of the variance (median)",
          f"- |cos(PC1, mean motion)| median {out['B']['abs_cos_pc1_vs_mean_motion_median']:.2f}; PC1 along the motion "
          f"(|cos|>0.8) at {out['B']['share_pc1_along_motion'] * 100:.0f}% of moving states; mean motion median "
          f"{out['B']['mean_motion_cm_median']:.1f} cm", "",
          "## C. Global primitive directions in noise (within-state contrasts)"]
    for fname, r in out["C"].items():
        md.append(f"- features `{fname}`: leave-one-state-out accuracy {r['loso_accuracy']:.2f} vs majority "
                  f"baseline {r['majority_baseline']:.2f} (n={r['n_test']})")
        for lab, d in sorted(r["directions"].items()):
            md.append(f"  - {lab}: {d['states']} states, split-half cos {d['split_half_cos']:.2f}, "
                      f"mean pairwise cos {d['mean_pairwise_cos']:.2f}")
    (root / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
