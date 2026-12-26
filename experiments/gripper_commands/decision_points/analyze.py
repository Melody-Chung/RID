"""decision_points analysis (CPU): noise nudge vs action residual at pi0-LIBERO decision points.

    python -m experiments.gripper_commands.decision_points.analyze --run runs/gripper_commands/decision_points/full --out runs/gripper_commands/decision_points/report
"""

import argparse
import json
from pathlib import Path

import numpy as np

ARMS = ("residual", "noise_map", "noise_jac", "noise_rand")
NAME = dict(residual="action residual", noise_map="noise, our map", noise_jac="noise, state's Jacobian",
            noise_rand="noise, random direction", best_of_16="best of 16 samples")
COLORS = dict(residual="#257de0", noise_map="#f47230", noise_jac="#00b894", noise_rand="#f2a600")
KINDS = ("motion", "gripper", "all")


def load(run):
    r = np.load(Path(run) / "raw.npz")
    d = {k: r[k] for k in r.files if k != "info_json"}
    d["info"] = json.loads(str(r["info_json"]))
    d["on"] = d["r_near"] <= d["r_thr"]
    d["success"] = d["r_reached"] & d["on"]
    return d


def sel(d, kind, arm=None, alpha=None):
    m = np.ones(len(d["r_arm"]), bool)
    if kind != "all":
        m &= d["r_kind"] == kind
    if arm is not None:
        m &= d["r_arm"] == arm
    if alpha is not None:
        m &= np.isclose(d["r_alpha"], alpha)
    return m


def analyze(d):
    alphas = d["info"]["alphas"]
    S = dict(info=d["info"], n_states=int(len(np.unique(d["r_state"]))),
             n_cases={k: int(sel(d, k, "best_of_16").sum()) for k in KINDS},
             states_kind={k: int(((d["s_kind"] == k) & d["s_choice_redecoded"]).sum()) for k in ("motion", "gripper")})
    curves = {}
    for kind in KINDS:
        curves[kind] = {}
        for arm in ARMS:
            rows = []
            for al in alphas:
                m = sel(d, kind, arm, al)
                rows.append(dict(alpha=al, n=int(m.sum()), reached=float(d["r_reached"][m].mean()),
                                 on=float(d["on"][m].mean()), success=float(d["success"][m].mean()),
                                 t=float(np.median(d["r_t"][m])), near=float(np.median(d["r_near"][m])),
                                 dA=float(np.median(d["r_dA"][m])), typ=float(np.median(d["r_typ"][m]))))
            curves[kind][arm] = rows
        m = sel(d, kind, "best_of_16")
        curves[kind]["best_of_16"] = dict(n=int(m.sum()), reached=float(d["r_reached"][m].mean()),
                                          on=float(d["on"][m].mean()), success=float(d["success"][m].mean()),
                                          near=float(np.median(d["r_near"][m])), typ=float(np.median(d["r_typ"][m])))
    S["curves"] = curves
    # snapping: for cases that reached the target, the median |t - 1| (0 = landed on the target centre)
    # and the on-manifold rate among reached results
    S["reached_on"] = {kind: {arm: float(d["on"][sel(d, kind, arm) & d["r_reached"]].mean())
                              if (sel(d, kind, arm) & d["r_reached"]).any() else float("nan") for arm in ARMS}
                       for kind in KINDS}
    # matched action change: success by bins of ||delta a||
    bins = np.array([0, 0.25, 0.5, 1.0, 2.0, 8.0])
    S["bins"] = bins.tolist()
    S["by_dA"] = {}
    for kind in KINDS:
        S["by_dA"][kind] = {}
        for arm in ARMS:
            m = sel(d, kind, arm)
            b = np.digitize(d["r_dA"][m], bins) - 1
            S["by_dA"][kind][arm] = [dict(n=int((b == k).sum()),
                                          success=float(d["success"][m][b == k].mean()) if (b == k).any() else None,
                                          reached=float(d["r_reached"][m][b == k].mean()) if (b == k).any() else None)
                                     for k in range(len(bins) - 1)]
    fit = np.asarray(d.get("s_fresh_in_target", []), float)
    S["fresh_in_target"] = float(np.mean(fit)) if len(fit) else float("nan")
    # decision rule: each arm at its own best strength (alpha means different amounts of change per arm)
    S["best"] = {kind: {arm: max(curves[kind][arm], key=lambda r: r["success"]) for arm in ARMS} for kind in KINDS}
    rule = {}
    for kind in KINDS:
        b = S["best"][kind]
        arm = "noise_map" if b["noise_map"]["success"] >= b["noise_jac"]["success"] else "noise_jac"
        nm, al = b[arm]["success"], b[arm]["alpha"]
        rnd_same = next(r for r in curves[kind]["noise_rand"] if r["alpha"] == al)["success"]
        res = b["residual"]["success"]
        if nm >= 0.5 and nm - res >= 0.2 and nm - rnd_same >= 0.2:
            v = "noise wins"
        elif b["noise_jac"]["success"] - b["noise_map"]["success"] >= 0.2 and b["noise_jac"]["success"] >= 0.5:
            v = "map too inaccurate (state Jacobian needed)"
        else:
            v = "same as residual (or no arm works)"
        rule[kind] = dict(verdict=v, noise_arm=arm, noise_best=nm, alpha=al, residual_best=res,
                          residual_alpha=b["residual"]["alpha"], random_same_alpha=rnd_same)
    S["rule"] = rule
    return S


def figures(out, S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "font.size": 9, "axes.edgecolor": "#9c9c9c"})
    cols = [("reached", "reached target mode"), ("on", "one of pi0's own actions"),
            ("success", "success"), ("typ", "noise |z|²/n")]
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.4), sharex=True)
    for r, kind in enumerate(("motion", "gripper")):
        for c, (key, title) in enumerate(cols):
            ax = axes[r, c]
            for arm in ARMS:
                rows = S["curves"][kind][arm]
                ax.plot([x["alpha"] for x in rows], [x[key] for x in rows], "-o", ms=4, lw=2, color=COLORS[arm],
                        label=NAME[arm])
            if key != "typ":
                b = S["curves"][kind]["best_of_16"][key]
                ax.axhline(b, color="#7a7a7a", ls="--", lw=1, label=NAME["best_of_16"])
                ax.set_ylim(-0.03, 1.03)
            ax.set_title(f"{kind} (n = {S['n_cases'][kind]}): {title}", fontsize=9)
            if r == 1:
                ax.set_xlabel("strength α (fraction of the gap to the target mode)")
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig_alpha.png", dpi=130)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    bins = S["bins"]
    lab = [f"{bins[k]:g}–{bins[k + 1]:g}" for k in range(len(bins) - 1)]
    w = 0.2
    for c, kind in enumerate(("motion", "gripper")):
        ax = axes[c]
        for k, arm in enumerate(ARMS):
            v = [x["success"] if x["success"] is not None and x["n"] >= 3 else np.nan for x in S["by_dA"][kind][arm]]
            ax.bar(np.arange(len(lab)) + (k - 1.5) * w, v, width=w * 0.9, color=COLORS[arm], label=NAME[arm])
        ax.set_xticks(np.arange(len(lab)), lab)
        ax.set_xlabel("action change ‖Δa‖, 8 steps (env units)")
        ax.set_title(f"{kind} decisions: success at matched action change (bins n ≥ 3)", fontsize=9)
        ax.set_ylim(0, 1.03)
    axes[0].set_ylabel("success")
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig_matched.png", dpi=130)
    plt.close(fig)


def report(S):
    f = lambda x, n=2: "—" if x is None or not np.isfinite(x) else f"{x:.{n}f}"
    c = S["info"]["checks"]
    md = ["# decision_points: noise nudge vs action residual at pi0-LIBERO decision points", "",
          f"jacobian states: {S['info']['n_candidates']} decision points, {S['n_states']} kept after re-decoding "
          f"({S['states_kind']['motion']} motion, {S['states_kind']['gripper']} gripper); two cases per state "
          f"(A→B and B→A): {S['n_cases']['all']} cases.", "",
          f"Checks: re-decoded vs saved samples max {c['redecode_err']:.3f} (float16 noise); determinism "
          f"{c['determinism']}; α = 0 returns the start sample (max {c['alpha0_err']}).", "",
          "Success = nearer the target mode's centre than the start mode's AND the 8-step action is within the 95th "
          "percentile of pi0's own nearest-sample distance (one of pi0's own actions).", ""]
    for kind in ("motion", "gripper", "all"):
        md += [f"## {kind} decisions ({S['n_cases'][kind]} cases)", "",
               "| arm | α | reached | on pi0's distribution | success | t (0 = start, 1 = target) | ‖Δa‖ | |z|²/n |",
               "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for arm in ARMS:
            for r in S["curves"][kind][arm]:
                md.append(f"| {NAME[arm]} | {r['alpha']:g} | {f(r['reached'])} | {f(r['on'])} | **{f(r['success'])}** | "
                          f"{f(r['t'])} | {f(r['dA'])} | {f(r['typ'])} |")
        b = S["curves"][kind]["best_of_16"]
        md.append(f"| {NAME['best_of_16']} | — | {f(b['reached'])} | {f(b['on'])} | **{f(b['success'])}** | — | — | "
                  f"{f(b['typ'])} |")
        md.append("")
    md += ["## Reached results that are still one of pi0's own actions", "",
           "| kind | " + " | ".join(NAME[a] for a in ARMS) + " |", "|---|" + "---:|" * len(ARMS)]
    for kind in KINDS:
        md.append(f"| {kind} | " + " | ".join(f(S["reached_on"][kind][a]) for a in ARMS) + " |")
    md += ["", "## Decision rule (each arm at its own best strength)", "",
           "| kind | best noise arm: success (α) | best residual: success (α) | random push at the noise arm's α | verdict |",
           "|---|---:|---:|---:|---|"]
    for kind in KINDS:
        r = S["rule"][kind]
        md.append(f"| {kind} | {NAME[r['noise_arm']]}: {f(r['noise_best'])} ({r['alpha']:g}) | "
                  f"{f(r['residual_best'])} ({r['residual_alpha']:g}) | {f(r['random_same_alpha'])} | {r['verdict']} |")
    md += ["", f"Fresh samples already in the target mode: {f(100 * S['fresh_in_target'], 0)} %.", "",
           "Figures: `fig_alpha.png` (vs strength), `fig_matched.png` (at matched action change)."]
    return "\n".join(md)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise SystemExit(f"{out}/summary.json exists; use a new --out")
    S = analyze(load(a.run))
    figures(out, S)
    (out / "summary.json").write_text(json.dumps(S, indent=2) + "\n")
    (out / "summary.md").write_text(report(S) + "\n")
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
