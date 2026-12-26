"""jacobian part 2 (offline, CPU): is the disagreement among pi0's own noise samples a usable "call Astra now"
trigger?

Data: an primitives / jacobian collect root (per state: K pi0 samples decoded from N(0, I), scene geometry, and for
oracle-driven episodes the oracle's target and gripper intent). Sample 0 is the one that was executed.

Disagreement features (first H steps):
  spread    mean per-axis sd of the K 8-step hand displacements (cm)
  pc1       sd along the first principal axis (cm)
  grip      minority share of the gripper sign
  bimodal   2-means on displacements (+ gripper): centre gap / pooled within-cluster sd, if minority >= 20 %
  choice    primitives "real choice": minority >= 20 % and groups >= 2 cm apart or a different gripper sign
"Needs help" labels
  oracle states: wrong_dir  pi0's executed displacement makes < 30 % of the progress toward the oracle's target
                            that the oracle's own move makes (or pi0 moves away), or pi0's gripper differs from
                            the oracle's intent
                 deficit    progress(oracle) - progress(pi0) in cm (continuous)
  pi0 states:    away       not holding and the hand ends the chunk farther (horizontally) from the target
                            object; or holding and farther from the container
Phases (geometry): free (not holding, > 10 cm from the object horizontally), near_obj (<= 10 cm), grasp (gripper
about to close, any sample), carry (holding, > 8 cm from container), place (holding, <= 8 cm), after (released).
Report: per phase spread / labels; AUC of each feature for each label (overall and within phase); and a trigger
simulation: call at the top q % most-disagreeing states, recall of the needs-help states vs calling at random.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from rid.mapper import NoiseMapper, calibrate
from experiments.policy_modes.primitives.analyze import HOLD_CM, disp, label, load

H = 8
VMAX = 1.0


def auc(score, y):
    score, y = np.asarray(score, float), np.asarray(y, bool)
    if y.all() or not y.any():
        return float("nan")
    r = np.argsort(np.argsort(score)) + 1.0
    # average ranks for ties
    for v in np.unique(score):
        m = score == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def two_means(D):
    c = D[np.argsort(np.linalg.norm(D - D.mean(0), axis=1))[[0, -1]]].copy()
    for _ in range(20):
        lab = np.argmin(((D[:, None] - c[None]) ** 2).sum(-1), 1)
        for k in (0, 1):
            if (lab == k).any():
                c[k] = D[lab == k].mean(0)
    return lab, c


def features(mapper, acts):
    D = np.stack([disp(mapper, a, H) for a in acts])
    G = np.sign(acts[:, :H, 6].mean(1))
    sd = D.std(0)
    ev = np.linalg.eigvalsh(np.cov(D.T))
    gshare = min((G > 0).mean(), (G <= 0).mean())
    X = np.concatenate([D, 3.0 * G[:, None]], 1)
    lab, c = two_means(X)
    minority = min(lab.mean(), 1 - lab.mean())
    within = np.sqrt(np.mean([((X[lab == k] - c[k]) ** 2).sum(1).mean() for k in (0, 1) if (lab == k).sum() > 1]))
    gap = float(np.linalg.norm(c[0] - c[1]))
    bimodal = gap / (within + 1e-6) if minority >= 0.2 else 0.0
    gdiff = len({np.sign(G[lab == k].mean()) for k in (0, 1) if (lab == k).any()}) > 1
    choice = minority >= 0.2 and (np.linalg.norm(D[lab == 0].mean(0) - D[lab == 1].mean(0)) >= 2.0 or gdiff) \
        if (lab == 0).any() and (lab == 1).any() else False
    return dict(spread=float(sd.mean()), pc1=float(np.sqrt(max(ev[-1], 0))), grip=float(gshare),
                bimodal=float(bimodal), choice=bool(choice)), D


def geometry(s):
    hand = np.asarray(s["hand"])
    interest = s["interest"]
    obj = np.asarray(s["objects"].get(interest[0], hand)) if interest else hand
    cont = np.asarray(s["objects"][interest[1]]) if len(interest) > 1 and interest[1] in s["objects"] else None
    holding = (s["last_grip"] or -1) > 0 and np.linalg.norm(obj - hand) < HOLD_CM
    return hand, obj, cont, holding


def phase(s, acts):
    hand, obj, cont, holding = geometry(s)
    if not holding:
        lifted = obj[2] - s.get("_obj_z0", obj[2]) > 3.0
        if lifted or (s["last_grip"] or -1) > 0 and np.linalg.norm(obj - hand) >= HOLD_CM and s.get("_was_holding"):
            return "after"
        if (acts[:, :H, 6].mean(1) > 0).any() and np.linalg.norm((obj - hand)[:2]) < 6.0:
            return "grasp"
        return "near_obj" if np.linalg.norm((obj - hand)[:2]) <= 10.0 else "free"
    if cont is not None and np.linalg.norm((cont - hand)[:2]) <= 8.0:
        return "place"
    return "carry"


def needs(s, d0, g0, nxt):
    out = {}
    hand, obj, cont, holding = geometry(s)
    it = s.get("intent")
    if s["driver"] == "oracle" and it:
        tgt = np.asarray(it["target"])
        want = np.clip(tgt - hand, -VMAX * H, VMAX * H)
        dist = np.linalg.norm(tgt - hand)
        p_or = dist - np.linalg.norm(tgt - hand - want)
        p_pi = dist - np.linalg.norm(tgt - hand - d0)
        gwrong = it.get("grip") in ("open", "close") and (g0 > 0) != (it["grip"] == "close")
        out["deficit"] = float(p_or - p_pi)
        out["wrong_dir"] = bool((p_or > 1.0 and p_pi < 0.3 * p_or) or gwrong)
    if s["driver"] == "pi0" and nxt is not None:
        h1 = np.asarray(nxt["hand"])
        ref = cont if holding and cont is not None else obj
        out["away"] = bool(np.linalg.norm((ref - h1)[:2]) > np.linalg.norm((ref - hand)[:2]) + 0.5)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--probe", required=True)
    p.add_argument("--out", default="")
    args = p.parse_args()
    mapper = NoiseMapper(calibrate(args.probe), 50, 32)
    data = load(args.root)
    eps = defaultdict(list)
    for s, z, a in data:
        eps[(s["task"], s["driver"], s["seed"])].append((s, a))
    rows = []
    for key, items in eps.items():
        items.sort(key=lambda x: x[0]["t"])
        obj_z0 = None
        was_holding = False
        for i, (s, a) in enumerate(items):
            hand, obj, cont, holding = geometry(s)
            obj_z0 = obj[2] if obj_z0 is None else obj_z0
            s["_obj_z0"], s["_was_holding"] = obj_z0, was_holding
            was_holding = was_holding or holding
            f, D = features(mapper, a)
            g0 = a[0, :H, 6].mean()
            r = dict(task=s["task"], driver=s["driver"], seed=s["seed"], t=s["t"], phase=phase(s, a),
                     prim0=label(s, a[0], D[0], H), **f)
            r.update(needs(s, D[0], g0, items[i + 1][0] if i + 1 < len(items) else None))
            rows.append(r)
    out = Path(args.out or Path(args.root) / "trigger")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "states.jsonl", "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    feats = ("spread", "pc1", "grip", "bimodal")
    phases = ("free", "near_obj", "grasp", "carry", "place", "after")
    med = lambda v: float(np.median(v)) if len(v) else float("nan")
    md = [f"# jacobian, part 2: pi0 sample disagreement as a call-Astra trigger ({len(rows)} states, root {args.root})", "",
          "## Disagreement by phase", "",
          "| phase | states | spread cm | pc1 cm | grip split | real choice | oracle: wrong_dir | pi0: away |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for ph in phases:
        rs = [r for r in rows if r["phase"] == ph]
        if not rs:
            continue
        wd = [r["wrong_dir"] for r in rs if "wrong_dir" in r]
        aw = [r["away"] for r in rs if "away" in r]
        md.append(f"| {ph} | {len(rs)} | {med([r['spread'] for r in rs]):.2f} | {med([r['pc1'] for r in rs]):.2f} | "
                  f"{np.mean([r['grip'] > 0.05 for r in rs]):.0%} | {np.mean([r['choice'] for r in rs]):.0%} | "
                  f"{np.mean(wd) if wd else float('nan'):.0%} (n={len(wd)}) | {np.mean(aw) if aw else float('nan'):.0%} (n={len(aw)}) |")
    md += ["", "## Does disagreement predict that help is needed? (AUC; 0.5 = chance)", "",
           "| label | subset | n | positives | " + " | ".join(feats) + " |", "|---|---|---:|---:|" + "---:|" * len(feats)]
    res = {}
    for lab in ("wrong_dir", "away"):
        for sub in ("all",) + phases:
            rs = [r for r in rows if lab in r and (sub == "all" or r["phase"] == sub)]
            if len(rs) < 15:
                continue
            y = [r[lab] for r in rs]
            a_ = [auc([r[f] for r in rs], y) for f in feats]
            res[f"{lab}|{sub}"] = dict(zip(feats, a_))
            md.append(f"| {lab} | {sub} | {len(rs)} | {np.mean(y):.0%} | " + " | ".join(f"{x:.2f}" for x in a_) + " |")
    rs = [r for r in rows if "deficit" in r]
    if rs:
        sp = np.array([r["spread"] for r in rs])
        de = np.array([r["deficit"] for r in rs])
        rk = lambda x: np.argsort(np.argsort(x))
        md += ["", f"Spearman(spread, oracle progress deficit) over {len(rs)} oracle states: "
                   f"{np.corrcoef(rk(sp), rk(de))[0, 1]:+.2f}"]
    md += ["", "## Trigger simulation: call Astra at the q % most-disagreeing states (spread)", "",
           "recall = share of needs-help states that get a call; random calling gives recall = q.", "",
           "| label | q=10% | 20% | 30% | 50% |", "|---|---:|---:|---:|---:|"]
    for lab in ("wrong_dir", "away"):
        rs = [r for r in rows if lab in r]
        if not rs:
            continue
        sp = np.array([r["spread"] for r in rs])
        y = np.array([r[lab] for r in rs])
        cells = []
        for q in (0.1, 0.2, 0.3, 0.5):
            thr = np.quantile(sp, 1 - q)
            cells.append(f"{(y & (sp >= thr)).sum() / max(y.sum(), 1):.0%}")
        md.append(f"| {lab} (base rate {y.mean():.0%}) | " + " | ".join(cells) + " |")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    (out / "summary.json").write_text(json.dumps(res, indent=2) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
