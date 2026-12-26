"""frs_vs_residual stage 1 analysis (CPU): success per arm and task, paired comparisons, per-chunk motion, decision rule.

    python -m experiments.mapper_vs_frs.frs_vs_residual.analyze_steering --run runs/mapper_vs_frs/frs_vs_residual/stage1 --stage0 runs/mapper_vs_frs/frs_vs_residual/stage0 \
        --calib runs/mapper_vs_frs/frs_vs_residual/calib/calib.json --out runs/mapper_vs_frs/frs_vs_residual/report1
"""

import argparse
import json
from math import comb
from pathlib import Path

import numpy as np

ARMS = ("base", "direct", "frs", "blend", "hybrid", "frs_paper", "map", "map_lam")
NAMES = dict(base="pi0.5 alone", direct="reference executed (direct)", frs="FRS (invert + decode)",
             blend="shrunk residual (blend)", hybrid="hybrid (blend far, FRS within 8 cm)",
             frs_paper="FRS as in the paper (rot 0, grip 0, chunk-averaged noise)", map="noise mapper, full offset", map_lam="noise mapper, lam x offset (FRS strength)")
PAIRS = (("frs", "base"), ("frs", "direct"), ("frs", "blend"), ("hybrid", "frs"), ("hybrid", "blend"),
         ("blend", "base"), ("direct", "base"), ("frs_paper", "frs"), ("frs_paper", "blend"), ("frs_paper", "base"),
         ("map", "direct"), ("map", "frs"), ("map", "frs_paper"), ("map", "base"), ("map_lam", "frs"),
         ("map_lam", "frs_paper"), ("map_lam", "blend"), ("map_lam", "map"), ("map_lam", "base"))


def load(run):
    rows = []
    for f in sorted(Path(run).glob("*/episodes.jsonl")):
        rows += [json.loads(l) for l in open(f)]
    return rows


def sign_test(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return float(min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n))


def paired(S, a, b, keys):
    """S[(arm, task, seed)] -> success. Returns diff, wins, losses, p, bootstrap 95% CI of the difference."""
    xa = np.array([S[(a,) + k] for k in keys], float)
    xb = np.array([S[(b,) + k] for k in keys], float)
    d = xa - xb
    rng = np.random.default_rng(0)
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    w, l = int((d > 0).sum()), int((d < 0).sum())
    return dict(diff=float(d.mean()), wins=w, losses=l, p=sign_test(w, l),
                ci=[float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--stage0", default=None)
    p.add_argument("--calib", default=None)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise SystemExit(f"{out}/summary.json exists; use a new --out")
    rows = load(a.run)
    arms = [x for x in ARMS if any(r["arm"] == x for r in rows)]
    tasks = sorted({r["task"] for r in rows})
    S = {(r["arm"], r["task"], r["seed"]): bool(r["success"]) for r in rows}
    keys = sorted({(r["task"], r["seed"]) for r in rows if all((x, r["task"], r["seed"]) in S for x in arms)})
    calib = json.loads(Path(a.calib).read_text()) if a.calib else {}
    sanity = {t: json.loads((Path(a.run) / f"libero_90_{t}" / "sanity.json").read_text()) for t in tasks}
    lang = {t: sanity[t].get("language", "") for t in tasks}
    R = dict(n_pairs=len(keys), arms=arms, tasks=tasks, calib=calib, rate={}, per_task={}, paired={}, chunks={},
             phase={}, sanity={})

    for arm in arms:
        R["rate"][arm] = float(np.mean([S[(arm,) + k] for k in keys]))
        R["per_task"][arm] = {str(t): float(np.mean([S[(arm, t, s)] for (tt, s) in keys if tt == t])) for t in tasks}
        rs = [r for r in rows if r["arm"] == arm and (r["task"], r["seed"]) in set(keys)]
        R["phase"][arm] = dict(first_hold=float(np.mean([r["first_hold"] is not None for r in rs])),
                               knocked=float(np.mean([r["knocked"] for r in rs])),
                               cont_moved_cm=float(np.median([r["cont_moved_cm"] or 0 for r in rs])),
                               steered_chunks=float(np.median([r["steered_chunks"] for r in rs])),
                               typ=float(np.median([r["typ_mean"] for r in rs])),
                               steps_success=float(np.median([r["steps"] for r in rs if r["success"]] or [np.nan])))
        ch = [c for r in rs for c in r["chunks"] if c.get("steer")]
        if ch:
            flat = [c for c in ch if c.get("cmd_dz") == 0]
            R["chunks"][arm] = dict(
                n=len(ch), progress_cm=float(np.median([c["progress_cm"] for c in ch])),
                progress_pos=float(np.mean([c["progress_cm"] > 0 for c in ch])),
                ortho_cm=float(np.median([c["ortho_cm"] for c in ch])),
                shrink_exec=float(np.median([c["shrink_exec"] for c in ch if c.get("shrink_exec") is not None] or [np.nan])),
                flat_n=len(flat),
                flat_dz_obj=float(np.mean([c["dz_cm"] for c in flat if c["phase"] == "obj"] or [np.nan])),
                flat_dz_cont=float(np.mean([c["dz_cm"] for c in flat if c["phase"] == "cont"] or [np.nan])))
            for key in ("typ_fp", "fp_dgrip", "fp_drot", "typ_map", "map_err", "map_dgrip", "map_drot"):
                vals = [c[key] for c in ch if c.get(key) is not None]
                if vals:
                    R["chunks"][arm][key] = float(np.median(vals))
            pushes = [np.abs(c["map_push"]).max() for c in ch if c.get("map_push") is not None]
            if pushes:
                R["chunks"][arm]["map_push_absmax_median"] = float(np.median(pushes))
                R["chunks"][arm]["map_push_at_clip"] = float(np.mean([q >= 7.99 for q in pushes]))
    for x, y in PAIRS:
        if x in arms and y in arms:
            R["paired"][f"{x}-{y}"] = paired(S, x, y, keys)
            per = [float(np.mean([S[(x, t, s)] for (tt, s) in keys if tt == t]) - np.mean(
                [S[(y, t, s)] for (tt, s) in keys if tt == t])) for t in tasks]
            R["paired"][f"{x}-{y}"]["tasks_pos_neg"] = [sum(v > 0 for v in per), sum(v < 0 for v in per)]
            R["paired"][f"{x}-{y}"]["task_sign_p"] = sign_test(sum(v > 0 for v in per), sum(v < 0 for v in per))
    if a.stage0:
        s0 = {(r["task"], r["seed"]): bool(r["success"]) for r in load(a.stage0) if r["arm"] == "base"}
        common = [k for k in keys if k in s0]
        R["sanity"]["base_stage0_vs_stage1_agree"] = float(np.mean([s0[k] == S[("base",) + k] for k in common])) if common else None
        R["sanity"]["base_stage0_rate_on_tasks"] = float(np.mean([s0[k] for k in common])) if common else None
    R["sanity"]["determinism_max"] = max(v["determinism"] for v in sanity.values())
    R["sanity"]["batched_vs_single_max"] = max(v["batched_vs_single"] for v in sanity.values())
    R["sanity"]["own_chunk_recon_vs_spread_median"] = float(np.median([v["own_chunk_recon_vs_spread"] for v in sanity.values()]))
    R["sanity"]["own_chunk_inverted_typ_median"] = float(np.median([v["own_chunk_inverted_typ"] for v in sanity.values()]))

    # tiers (DESIGN amendment): main = base <= 0.5 in stage 0, harm = 0.5 < base <= 0.8; the decision rule uses main
    harm = set()
    if a.stage0 and (Path(a.stage0) / "tasks.json").exists():
        harm = set(json.loads((Path(a.stage0) / "tasks.json").read_text()).get("harm_tier", []))
    R["tiers"] = {}
    for tier, ks in (("all", keys), ("main", [k for k in keys if k[0] not in harm]), ("harm", [k for k in keys if k[0] in harm])):
        if not ks:
            continue
        T = dict(n=len(ks), tasks=sorted({k[0] for k in ks}), rate={x: float(np.mean([S[(x,) + k] for k in ks])) for x in arms},
                 paired={})
        for x, y in PAIRS:
            if x in arms and y in arms:
                d = paired(S, x, y, ks)
                tt = T["tasks"]
                per = [float(np.mean([S[(x, t, s)] for (q, s) in ks if q == t]) - np.mean([S[(y, t, s)] for (q, s) in ks if q == t]))
                       for t in tt]
                d["tasks_pos_neg"] = [sum(v > 0 for v in per), sum(v < 0 for v in per)]
                d["task_sign_p"] = sign_test(*d["tasks_pos_neg"])
                T["paired"][f"{x}-{y}"] = d
        R["tiers"][tier] = T
    main_t = R["tiers"].get("main", R["tiers"]["all"])

    # decision rule (DESIGN.md), on the main tier
    rt = main_t["rate"]
    v = []
    pr = main_t["paired"]
    reproduced = "frs" in rt and "base" in rt and rt["frs"] >= rt["base"] + 0.10 and rt["frs"] > rt.get("direct", -1)
    v.append("1. FRS reproduced (frs >= base + 10 and > direct): " + ("YES" if reproduced else "NO"))
    if "blend" in rt:
        d = rt["frs"] - rt["blend"]
        same = abs(d) <= 0.05 and pr["frs-blend"]["task_sign_p"] > 0.2
        v.append(f"2. FRS ~ shrunk residual (|frs - blend| <= 5, no consistent per-task sign): {'YES' if same else 'NO'} "
                 f"(diff {d:+.3f}, tasks +/- {pr['frs-blend']['tasks_pos_neg']}, p {pr['frs-blend']['task_sign_p']:.2f})")
        rem = d >= 0.10
        at_dec = rem and "hybrid" in rt and abs(rt["hybrid"] - rt["frs"]) <= 0.05
        v.append(f"3. noise-specific remainder (frs >= blend + 10): {'YES' if rem else 'NO'}"
                 + (f"; at decision points (hybrid within 5 of frs): {'YES' if at_dec else 'NO'}" if rem else ""))
    if "map" in rt:
        fid = R["chunks"].get("map", {}).get("shrink_exec", np.nan)
        v.append(f"4. mapper is faithful (median executed ratio within 0.9-1.1): {'YES' if 0.9 <= fid <= 1.1 else 'NO'} ({fid:.2f})")
        if "direct" in rt:
            d = rt["map"] - rt["direct"]
            v.append(f"5. mapper ~ direct (|map - direct| <= 5): {'YES' if abs(d) <= 0.05 else 'NO'} (diff {d:+.3f})")
    if "map_lam" in rt:
        fid = R["chunks"].get("map_lam", {}).get("shrink_exec", np.nan) / max(calib.get("lam", np.nan), 1e-9)
        v.append(f"4b. lam-mapper is faithful (executed ratio / lam within 0.9-1.1): {'YES' if 0.9 <= fid <= 1.1 else 'NO'} ({fid:.2f})")
        v.append(f"7. same-strength mapper: map_lam - frs = {rt['map_lam'] - rt.get('frs', np.nan):+.3f}; "
                 f"map_lam - blend = {rt['map_lam'] - rt.get('blend', np.nan):+.3f}")
    if "frs_paper" in rt and "frs" in rt:
        d = rt["frs_paper"] - rt["frs"]
        v.append(f"6. our FRS variant representative (|frs_paper - frs| <= 5): {'YES' if abs(d) <= 0.05 else 'NO'}; "
                 f"favoured FRS (frs_paper <= frs - 10): {'YES' if d <= -0.10 else 'NO'} (diff {d:+.3f})")
    if not reproduced:
        v.append("-> FRS not reproduced: read 2-3 with care (DESIGN: stop and debug first)")
    R["verdict"] = v

    md = ["# frs_vs_residual stage 1: FRS vs a shrunk residual (pi0.5-LIBERO, oracle direction commands)", "",
          f"{len(tasks)} libero_90 tasks x 10 seeds (100-109), paired across arms: n = {len(keys)} episodes per arm. "
          f"Blend factor lam = {calib.get('lam', float('nan')):.3f} (median FRS shrink, IQR {calib.get('q25', np.nan):.2f}-"
          f"{calib.get('q75', np.nan):.2f}, {calib.get('n_chunks', 0)} calibration chunks; flow_inversion on pi0 gave 0.656).", "",
          "## Success", "", "| arm | success | rate | first hold | knocked before hold | steered chunks | noise abs(z)^2/n | steps (successes) |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in arms:
        ph = R["phase"][arm]
        md.append(f"| {NAMES[arm]} | {int(round(rt[arm] * len(keys)))}/{len(keys)} | **{rt[arm]:.2f}** | {ph['first_hold']:.2f} | "
                  f"{ph['knocked']:.2f} | {ph['steered_chunks']:.0f} | {ph['typ']:.2f} | {ph['steps_success']:.0f} |")
    md += ["", "## By tier (main: stage-0 base <= 0.5, decides; harm: 0.5 < base <= 0.8)", "",
           "| tier | tasks | n | " + " | ".join(arms) + " | frs - blend [CI] | blend - base | frs - base |",
           "|---|---|---:|" + "---:|" * len(arms) + "---|---|---|"]
    for tier, T in R["tiers"].items():
        f = lambda k: (f"{T['paired'][k]['diff']:+.2f} [{T['paired'][k]['ci'][0]:+.2f}, {T['paired'][k]['ci'][1]:+.2f}]"
                       if k in T["paired"] else "-")
        md.append(f"| {tier} | {','.join(map(str, T['tasks']))} | {T['n']} | " + " | ".join(f"{T['rate'][x]:.2f}" for x in arms)
                  + f" | {f('frs-blend')} | {f('blend-base')} | {f('frs-base')} |")
    md += ["", "## Paired differences (episode level; sign test over discordant pairs, bootstrap 95% CI; per-task signs)", "",
           "| comparison | difference | CI | episodes +/- | p | tasks +/- | p (tasks) |", "|---|---:|---|---|---:|---|---:|"]
    for k, d in pr.items():
        md.append(f"| {k} | {d['diff']:+.3f} | [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}] | {d['wins']}/{d['losses']} | {d['p']:.3f} | "
                  f"{d['tasks_pos_neg'][0]}/{d['tasks_pos_neg'][1]} | {d['task_sign_p']:.2f} |")
    md += ["", "## Per task (success rate of 10)", "", "| task | " + " | ".join(arms) + " | language |",
           "|---|" + "---:|" * len(arms) + "---|"]
    for t in tasks:
        md.append(f"| {t} | " + " | ".join(f"{R['per_task'][x][str(t)]:.1f}" for x in arms) + f" | {lang[t]} |")
    md += ["", "## Steered chunks (5 executed steps each)", "",
           "progress = hand motion along the commanded direction; ortho = motion off it; flat dz = mean vertical motion on "
           "chunks whose command has no vertical part (negative = going down: 'affordance' pull toward grasping / placing).", "",
           "| arm | chunks | progress (cm) | progress > 0 | ortho (cm) | executed shrink | flat chunks | flat dz, object phase | flat dz, container phase |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, c in R["chunks"].items():
        md.append(f"| {NAMES[arm]} | {c['n']} | {c['progress_cm']:.2f} | {c['progress_pos']:.2f} | {c['ortho_cm']:.2f} | "
                  f"{c['shrink_exec']:.2f} | {c['flat_n']} | {c['flat_dz_obj']:+.2f} | {c['flat_dz_cont']:+.2f} |")
    extra = [(arm, c) for arm, c in R["chunks"].items() if "typ_fp" in c or "typ_map" in c]
    if extra:
        md += ["", "## Amendment 3 arms: noise and side effects on steered chunks (medians)", "",
               "| arm | abs(z)^2/n of executed noise | gripper change | rotation change | mapper offset error | mapper max push | push at clip |",
               "|---|---:|---:|---:|---:|---:|---:|"]
        for arm, c in extra:
            g = lambda k: f"{c[k]:.3f}" if k in c else "-"
            if arm == "frs_paper":
                md.append(f"| {NAMES[arm]} | {g('typ_fp')} | {g('fp_dgrip')} | {g('fp_drot')} | - | - | - |")
            else:
                md.append(f"| {NAMES[arm]} | {g('typ_map')} | {g('map_dgrip')} | {g('map_drot')} | {g('map_err')} | "
                          f"{g('map_push_absmax_median')} | {g('map_push_at_clip')} |")
    md += ["", "## Decision rule", ""] + [f"- {x}" for x in v]
    s = R["sanity"]
    md += ["", "## Sanity", "",
           f"- same noise twice -> max action difference {s['determinism_max']:.3g}; batched vs single decoder {s['batched_vs_single_max']:.3g}",
           f"- policy's own chunk, 10-step reverse Euler and back: error / noise-to-noise gap = {s['own_chunk_recon_vs_spread_median']:.2f} "
           f"(median over tasks); inverted |z|^2/n = {s['own_chunk_inverted_typ_median']:.2f} (prior 1)",
           f"- FRS noise on commanded chunks |z|^2/n = {calib.get('typ_frs_median', np.nan):.2f}; FRS changes gripper by "
           f"{calib.get('frs_dgrip_mean', np.nan):.4f} and rotation by {calib.get('frs_drot_mean', np.nan):.4f} env units (we edit translation only)",
           f"- base stage 0 vs stage 1 (same seeds and noise stream) agree on {s.get('base_stage0_vs_stage1_agree')} of episodes; "
           f"stage-0 base rate on these tasks {s.get('base_stage0_rate_on_tasks')}",
           f"- direct moves the hand along the command on {R['chunks'].get('direct', {}).get('progress_pos', float('nan')):.2f} "
           "of steered chunks (DESIGN: >= 0.90)"]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    (out / "summary.json").write_text(json.dumps(R, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw=dict(width_ratios=[3, 1]))
    w = 0.8 / len(arms)
    for j, arm in enumerate(arms):
        ax[0].bar(np.arange(len(tasks)) + j * w, [R["per_task"][arm][str(t)] for t in tasks], w, label=NAMES[arm])
    ax[0].set_xticks(np.arange(len(tasks)) + 0.4 - w / 2)
    ax[0].set_xticklabels(tasks)
    ax[0].set_xlabel("libero_90 task")
    ax[0].set_ylabel("success (of 10)")
    ax[0].legend(fontsize=7)
    if "blend" in arms:
        x = [R["per_task"]["blend"][str(t)] for t in tasks]
        y = [R["per_task"]["frs"][str(t)] for t in tasks]
        ax[1].scatter(x, y)
        for t, xi, yi in zip(tasks, x, y):
            ax[1].annotate(str(t), (xi, yi), fontsize=7)
        ax[1].plot([0, 1], [0, 1], "k--", lw=0.8)
        ax[1].set_xlabel("shrunk residual (blend)")
        ax[1].set_ylabel("FRS")
        ax[1].set_title("per task")
    fig.tight_layout()
    fig.savefig(out / "fig_success.png", dpi=130)
    print("\n".join(md))


if __name__ == "__main__":
    main()
