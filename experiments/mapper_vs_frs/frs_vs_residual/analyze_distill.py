"""frs_vs_residual stage 2 analysis (CPU): learners without a commander on held-out seeds, normal and perturbed starts.

    python -m experiments.mapper_vs_frs.frs_vs_residual.analyze_distill --eval runs/mapper_vs_frs/frs_vs_residual/s2eval --data runs/mapper_vs_frs/frs_vs_residual/s2data \
        --learners runs/mapper_vs_frs/frs_vs_residual/learners[,runs/mapper_vs_frs/frs_vs_residual/learners_paper,runs/mapper_vs_frs/frs_vs_residual/learners_map] --out runs/mapper_vs_frs/frs_vs_residual/report2

The learner arms of DESIGN amendment 3 (dsbc_paper, dsbc_map, rbc_map) are reported when present. Every comparison is
paired on the (task, seed) pairs where both arms ran (a learner exists only for tasks with >= 3 successes of its source).
"""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.mapper_vs_frs.frs_vs_residual.analyze_steering import load, paired

ARMS = ("base", "dsbc", "rbc", "rbc_tr", "dsbc_paper", "dsbc_map", "rbc_map")
NAMES = dict(base="pi0.5 alone", dsbc="noise policy (DSBC, our FRS)", rbc="residual policy, dims 0-5",
             rbc_tr="residual policy, translation only", dsbc_paper="noise policy (DSBC, paper FRS, chunk-averaged)",
             dsbc_map="noise policy (mapper push, FRS strength)", rbc_map="residual policy dims 0-5, mapper rollouts")
PAIRS = (("dsbc", "base"), ("rbc", "base"), ("rbc_tr", "base"), ("dsbc", "rbc"), ("dsbc", "rbc_tr"),
         ("dsbc_paper", "base"), ("dsbc_map", "base"), ("rbc_map", "base"), ("dsbc_map", "dsbc_paper"),
         ("dsbc_map", "dsbc"), ("dsbc_paper", "dsbc"), ("dsbc_map", "rbc_map"), ("dsbc_paper", "rbc"))
SOURCE = dict(learners="frs_rec", learners_paper="frs_paper_rec", learners_map="map_lam_rec")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--learners", required=True, help="comma list of learner dirs")
    p.add_argument("--stage1", default=None)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise SystemExit(f"{out}/summary.json exists; use a new --out")
    rows = load(a.eval)
    trains = {Path(d).name: json.loads((Path(d) / "train_report.json").read_text()) for d in a.learners.split(",")}
    train = trains.get("learners", next(iter(trains.values())))
    data = [r for r in load(a.data) if r["arm"] == "frs_rec"]
    perts = sorted({float(r["perturb"]) for r in rows})
    arms = [x for x in ARMS if any(r["arm"] == x for r in rows)]
    tasks = sorted({r["task"] for r in rows if r["arm"] != "base"})
    R = dict(tasks=tasks, perturbs=perts, results={}, train=trains)
    md = ["# frs_vs_residual stage 2: distilling steered rollouts into a noise policy vs a residual policy", "",
          "Learners: per task, ridge regression on pi0.5's pooled prefix features + robot state, trained on the "
          "successful steered episodes of seeds 100-119 (oracle commander). Evaluation: no commander, held-out seeds "
          "120-129, normal start and a scripted pre-move (perturbed start). Comparisons are paired on the (task, seed) "
          "pairs where both arms ran.", "",
          "## Training data (FRS rollouts as in stage 1)", "",
          "| task | FRS successes (of 20) | chunks | steered | CV R^2 noise | CV R^2 residual 0-5 | CV R^2 residual 0-2 | noise policy mean abs(z)^2/n |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for t in sorted(int(x) for x in train):
        v = train[str(t)]
        if not v.get("trained"):
            md.append(f"| {t} | {v['successful_episodes']} | - | - | - | - | - | - (not trained, < 3 successes) |")
            continue
        md.append(f"| {t} | {v['successful_episodes']} | {v['chunks']} | {v['steered_frac']:.2f} | {v['dsbc_cv_r2']:.2f} | "
                  f"{v['rbc_cv_r2']:.2f} | {v['rbc_tr_cv_r2']:.2f} | {v['dsbc_mean_typ']:.2f} |")
    for name, tr in trains.items():
        if name == "learners":
            continue
        md += ["", f"## Training data ({SOURCE.get(name, name)} rollouts, `{name}`)", "",
               "| task | successes (of 20) | chunks | steered | learner: CV R^2 | learner: mean abs(target) or abs(z)^2/n |",
               "|---|---:|---:|---:|---|---|"]
        for t in sorted(int(x) for x in tr):
            v = tr[str(t)]
            if not v.get("trained"):
                md.append(f"| {t} | {v['successful_episodes']} | - | - | not trained (< 3 successes) | - |")
                continue
            ls = [k[:-6] for k in v if k.endswith("_cv_r2")]
            r2 = ", ".join(f"{x} {v[x + '_cv_r2']:.2f}" for x in ls)
            mag = ", ".join(f"{x} {v[k]:.2f}" for x in ls for k in (f"{x}_mean_typ", f"{x}_push_abs", f"{x}_target_abs") if k in v)
            md.append(f"| {t} | {v['successful_episodes']} | {v['chunks']} | {v['steered_frac']:.2f} | {r2} | {mag} |")
    for pert in perts:
        rs = [r for r in rows if float(r["perturb"]) == pert]
        S = {(r["arm"], r["task"], r["seed"]): bool(r["success"]) for r in rs}
        res = dict(rate={}, rate_base_same={}, n={}, per_task={}, paired={}, typ={})
        for arm in arms:
            ks = sorted({(r["task"], r["seed"]) for r in rs if r["arm"] == arm and ("base", r["task"], r["seed"]) in S})
            res["n"][arm] = len(ks)
            res["rate"][arm] = float(np.mean([S[(arm,) + k] for k in ks])) if ks else float("nan")
            res["rate_base_same"][arm] = float(np.mean([S[("base",) + k] for k in ks])) if ks else float("nan")
            res["per_task"][arm] = {str(t): float(np.mean([S[(arm, t, s)] for (tt, s) in ks if tt == t]))
                                    for t in tasks if any(tt == t for tt, _ in ks)}
            res["typ"][arm] = float(np.median([r["typ_mean"] for r in rs if r["arm"] == arm]))
        for x, y in PAIRS:
            if x in arms and y in arms:
                ks = sorted({(r["task"], r["seed"]) for r in rs if (x, r["task"], r["seed"]) in S and (y, r["task"], r["seed"]) in S})
                if ks:
                    res["paired"][f"{x}-{y}"] = dict(paired(S, x, y, ks), n=len(ks), rate_x=float(np.mean([S[(x,) + k] for k in ks])),
                                                     rate_y=float(np.mean([S[(y,) + k] for k in ks])))
        # the original decision rule: tasks where dsbc, rbc, rbc_tr and base all ran
        core = [x for x in ("base", "dsbc", "rbc", "rbc_tr") if x in arms]
        ck = sorted({(r["task"], r["seed"]) for r in rs if all((x, r["task"], r["seed"]) in S for x in core)})
        res["core_n"] = len(ck)
        res["core_rate"] = {x: float(np.mean([S[(x,) + k] for k in ck])) if ck else float("nan") for x in core}
        R["results"][str(pert)] = res
        md += ["", f"## {'Normal start' if pert == 0 else f'Perturbed start ({pert:g} cm pre-move)'}", "",
               "| arm | n | rate | base on the same episodes | abs(z)^2/n | " + " | ".join(f"task {t}" for t in tasks) + " |",
               "|---|---:|---:|---:|---:|" + "---:|" * len(tasks)]
        for arm in arms:
            md.append(f"| {NAMES[arm]} | {res['n'][arm]} | **{res['rate'][arm]:.2f}** | {res['rate_base_same'][arm]:.2f} | "
                      f"{res['typ'][arm]:.2f} | " + " | ".join(f"{res['per_task'][arm][str(t)]:.2f}" if str(t) in res["per_task"][arm]
                                                            else "-" for t in tasks) + " |")
        md += ["", "| comparison | n | rates | difference | CI | episodes +/- | p |", "|---|---:|---|---:|---|---|---:|"]
        for k, d in res["paired"].items():
            md.append(f"| {k} | {d['n']} | {d['rate_x']:.2f} vs {d['rate_y']:.2f} | {d['diff']:+.3f} | "
                      f"[{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}] | {d['wins']}/{d['losses']} | {d['p']:.3f} |")
    v = []
    r0 = R["results"].get("0.0")
    rp = [R["results"][str(x)] for x in perts if x > 0]
    if r0 and "dsbc" in r0["core_rate"]:
        rt = r0["core_rate"]
        v.append(f"DSBC reproduced (dsbc >= base + 10 on held-out seeds): {'YES' if rt['dsbc'] >= rt['base'] + 0.10 else 'NO'} "
                 f"({rt['dsbc']:.2f} vs {rt['base']:.2f}, n = {r0['core_n']})")
        best_r = max(rt.get("rbc", -1), rt.get("rbc_tr", -1))
        if rp:
            rq = rp[0]["core_rate"]
            best_rp = max(rq.get("rbc", -1), rq.get("rbc_tr", -1))
            gap0, gapp = rt["dsbc"] - best_r, rq["dsbc"] - best_rp
            matters = gap0 >= 0.10 and gapp >= gap0
            not_m = abs(gap0) <= 0.05 and abs(gapp) <= 0.05
            v.append(f"noise space matters (dsbc >= best residual + 10, gap not smaller when perturbed): "
                     f"{'YES' if matters else 'NO'} (gap {gap0:+.2f} normal, {gapp:+.2f} perturbed)")
            v.append(f"noise space does not matter (best residual within 5 of dsbc on both): {'YES' if not_m else 'NO'}")

    def gap(res, k):
        d = res["paired"].get(k) if res else None
        return d["diff"] if d else None
    if r0 and "dsbc_map-dsbc_paper" in r0["paired"]:
        g0 = gap(r0, "dsbc_map-dsbc_paper")
        gp = gap(rp[0], "dsbc_map-dsbc_paper") if rp else None
        v.append(f"[amendment 3] mapper can take FRS's place as the DSBC labeller (dsbc_map >= dsbc_paper - 5, normal start): "
                 f"{'YES' if g0 >= -0.05 else 'NO'} (diff {g0:+.3f}" + (f", perturbed {gp:+.3f})" if gp is not None else ")"))
        better = g0 >= 0.10 and (gp is None or gp >= g0)
        v.append(f"[amendment 3] mapper is better (>= +10 and not smaller when perturbed): {'YES' if better else 'NO'}")
    if r0 and "dsbc_map-rbc_map" in r0["paired"]:
        g0 = gap(r0, "dsbc_map-rbc_map")
        gp = gap(rp[0], "dsbc_map-rbc_map") if rp else None
        v.append(f"[amendment 3] noise space matters with mapper labels (dsbc_map >= rbc_map + 10): {'YES' if g0 >= 0.10 else 'NO'}; "
                 f"does not (within 5 on both starts): {'YES' if abs(g0) <= 0.05 and (gp is None or abs(gp) <= 0.05) else 'NO'} "
                 f"(diff {g0:+.3f}" + (f", perturbed {gp:+.3f})" if gp is not None else ")"))
    R["verdict"] = v
    md += ["", "## Decision rule", ""] + [f"- {x}" for x in v]
    if a.stage1:
        s1 = {(r["task"], r["seed"]): r["success"] for r in load(a.stage1) if r["arm"] == "frs"}
        dd = {(r["task"], r["seed"]): r["success"] for r in data}
        common = [k for k in dd if k in s1]
        if common:
            agree = float(np.mean([s1[k] == dd[k] for k in common]))
            R["frs_replay_agree"] = agree
            md += ["", f"Sanity: stage-1 FRS and the stage-2 data collection (same seeds 100-109, same noise stream) agree "
                   f"on {agree:.2f} of {len(common)} episodes."]
        for src, arm1 in (("frs_paper_rec", "frs_paper"), ("map_lam_rec", "map_lam")):
            s1b = {(r["task"], r["seed"]): r["success"] for r in load(a.stage1) if r["arm"] == arm1}
            ddb = {(r["task"], r["seed"]): r["success"] for r in load(a.data) if r["arm"] == src}
            cb = [k for k in ddb if k in s1b]
            if cb:
                ag = float(np.mean([s1b[k] == ddb[k] for k in cb]))
                R[f"{arm1}_replay_agree"] = ag
                md.append(f"Sanity: stage-1 `{arm1}` and stage-2 `{src}` agree on {ag:.2f} of {len(cb)} episodes.")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    (out / "summary.json").write_text(json.dumps(R, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
