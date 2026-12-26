"""oracle_selection analysis (CPU): success per arm, pass@8 per initial state, how much the oracle's choice matters per chunk,
failure phases, sanity. Writes summary.md, summary.json and figures.

    CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu python -m experiments.planner_steering.oracle_selection.analyze \
        --run runs/planner_steering/oracle_selection/full --out runs/planner_steering/oracle_selection/report
"""

import argparse
import json
from pathlib import Path

import numpy as np

ARM_ORDER = ["pi0", "pass8_any", "greedy_noise", "oracle_noise", "oracle_resid"]
LABEL = {"pi0": "pi0 alone", "pass8_any": "any of 8 pi0 runs", "greedy_noise": "oracle, no look-ahead",
         "oracle_noise": "oracle over noise", "oracle_resid": "oracle over residuals"}
COLOR = {"pi0": "#257de0", "pass8_any": "#f47230", "greedy_noise": "#00b894", "oracle_noise": "#f2a600",
         "oracle_resid": "#ee7fac"}
REACH_XY, REACH_Z, KNOCK_CM, NEAR_CM = 3.0, 8.0, 5.0, 10.0


def load(run):
    rows, sanity = [], {}
    for d in sorted(Path(run).glob("*_*")):
        f = d / "episodes.jsonl"
        if f.exists():
            rows += [json.loads(x) for x in open(f)]
        s = d / "sanity.json"
        if s.exists():
            sanity[d.name] = json.loads(s.read_text())
    return rows, sanity


def failure_phase(r):
    o0 = np.asarray(r["o0"])
    reached = held = knocked = False
    for c in r["chunks"]:
        hand, obj = np.asarray(c["hand"]), np.asarray(c["obj"])
        if c["holding"]:
            held = True
        if not held and np.linalg.norm((obj - o0)[:2]) > KNOCK_CM:
            knocked = True
        if np.linalg.norm((hand - obj)[:2]) < REACH_XY and hand[2] - obj[2] < REACH_Z:
            reached = True
    if knocked and not held:
        return "knocked before any hold"
    if not reached:
        return "never reached the object"
    if not held:
        return "reached, never held"
    return "held, not placed"


def stage(s):
    return 2 if s >= 900 else (1 if s > 0 else 0)


def chunk_stats(r):
    """Per oracle chunk: phase before the choice, chosen != 0, stage jump, within-stage gain (score units ~ cm)."""
    out, prev = [], None
    for c in r["chunks"]:
        sc = c.get("scores")
        if sc:
            if prev is None:
                ph = "far from object"
            elif prev["holding"]:
                ph = "holding"
            else:
                d = np.linalg.norm((np.asarray(prev["hand"]) - np.asarray(prev["obj"]))[:2])
                ph = "near object" if d < NEAR_CM else "far from object"
            s0, sb = sc[0], max(sc)
            out.append(dict(phase=ph, changed=c["chosen"] != 0, jump=stage(sb) > stage(s0),
                            gain=sb - s0 if stage(sb) == stage(s0) else None, spread=max(sc) - min(sc)))
        prev = c
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise SystemExit(f"{out}/summary.json exists; use a new --out")
    rows, sanity = load(a.run)
    tasks = sorted({r["task"] for r in rows})
    by = {}
    for r in rows:
        by.setdefault((r["task"], r["arm"]), []).append(r)

    # ---- success per arm
    succ = {}
    per_state = {}
    for t in tasks:
        p8 = by.get((t, "pass8"), [])
        seeds = sorted({r["seed"] for r in p8})
        st = {s: [r for r in p8 if r["seed"] == s] for s in seeds}
        per_state[t] = {s: dict(pi0=bool(next(r["success"] for r in v if r["stream"] == 0)),
                                pass8=int(sum(r["success"] for r in v)), n=len(v)) for s, v in st.items()}
        succ[(t, "pi0")] = (sum(v["pi0"] for v in per_state[t].values()), len(seeds))
        succ[(t, "pass8_any")] = (sum(v["pass8"] > 0 for v in per_state[t].values()), len(seeds))
        for arm in ("greedy_noise", "oracle_noise", "oracle_resid", "oracle_k1"):
            rs = by.get((t, arm), [])
            if rs:
                succ[(t, arm)] = (sum(r["success"] for r in rs), len(rs))
                for r in rs:
                    per_state[t].setdefault(r["seed"], {})[arm] = bool(r["success"])

    def pooled(arm):
        v = [succ[(t, arm)] for t in tasks if (t, arm) in succ]
        return (sum(x[0] for x in v), sum(x[1] for x in v)) if v else None

    # ---- decision rule (pooled; only when both oracles and pi0 cover the same tasks)
    P, ON, OR = pooled("pi0"), pooled("oracle_noise"), pooled("oracle_resid")
    verdict = "not decided (missing arms)"
    if P and ON and OR and P[1] == ON[1] == OR[1]:
        d_noise, d_res = ON[0] - P[0], ON[0] - OR[0]
        if d_noise <= 3:
            verdict = "NO ROOM: oracle over noise <= pi0 + 3"
        elif d_noise >= 6 and d_res >= 4:
            verdict = "ROOM, NOISE SPECIAL: oracle over noise >= pi0 + 6 and >= oracle over residuals + 4"
        elif d_noise >= 6 and OR[0] - P[0] >= 6 and abs(d_res) <= 3:
            verdict = "ROOM FROM SEARCH, NOT NOISE: both oracles >= pi0 + 6, within 3 of each other"
        else:
            verdict = "INCONCLUSIVE: add seeds 110-119"

    # ---- failure phases
    fails = {}
    for (t, arm), rs in by.items():
        for r in rs:
            if arm == "pass8" and r["stream"] != 0:
                continue
            name = "pi0" if arm == "pass8" else arm
            if not r["success"]:
                f = failure_phase(r)
                fails.setdefault(name, {}).setdefault(f, 0)
                fails[name][f] += 1

    # ---- chunk-level choice stats
    cstats = {}
    for arm in ("oracle_noise", "oracle_resid", "greedy_noise"):
        cs = [c for t in tasks for r in by.get((t, arm), []) for c in chunk_stats(r)]
        for ph in ("far from object", "near object", "holding", "all"):
            sel = [c for c in cs if ph == "all" or c["phase"] == ph]
            if not sel:
                continue
            gains = [c["gain"] for c in sel if c["gain"] is not None]
            cstats[(arm, ph)] = dict(n=len(sel), changed=float(np.mean([c["changed"] for c in sel])),
                                     jump=float(np.mean([c["jump"] for c in sel])),
                                     gain_median=float(np.median(gains)) if gains else None,
                                     spread_median=float(np.median([c["spread"] for c in sel
                                                                    if c["spread"] < 500])) if gains else None)

    # ---- sanity: oracle_k1 reproduces pass8 stream 0; worker sync
    k1 = {}
    for t in tasks:
        for r in by.get((t, "oracle_k1"), []):
            ref = next((x for x in by.get((t, "pass8"), []) if x["seed"] == r["seed"] and x["stream"] == 0), None)
            if ref:
                n = min(len(r["chunks"]), len(ref["chunks"]))
                k1[f"{t}/{r['seed']}"] = float(max(np.max(np.abs(np.asarray(r["chunks"][i]["hand"]) -
                                                                  np.asarray(ref["chunks"][i]["hand"])))
                                                   for i in range(n)))
    sync = max((c.get("sync", 0.0) for r in rows for c in r["chunks"]), default=0.0)
    typs = {arm: float(np.median([r["typ_mean"] for t in tasks for r in by.get((t, arm), [])]))
            for arm in ("pass8", "oracle_noise", "oracle_resid", "greedy_noise") if any(by.get((t, arm)) for t in tasks)}
    times = {arm: float(np.median([r["elapsed_s"] for t in tasks for r in by.get((t, arm), [])]))
             for arm in ("pass8", "oracle_noise", "oracle_resid", "greedy_noise") if any(by.get((t, arm)) for t in tasks)}

    # ---- summary.md
    L = ["# oracle_selection: how much of pi0's failure can be fixed by choosing its noise?", "",
         "Oracle = at every 8-step chunk, try each candidate in the simulator (its chunk, then pi0 alone for the "
         "look-ahead), keep the best by a ground-truth score. Not a method: it measures the room for any noise-space "
         "selector. Success out of n initial states (seeds 100-109).", ""]
    hdr = "| arm | " + " | ".join(f"task {t}" for t in tasks) + " | pooled |"
    L += [hdr, "|---|" + "---:|" * (len(tasks) + 1)]
    for arm in ARM_ORDER + ["oracle_k1"]:
        if not any((t, arm) in succ for t in tasks):
            continue
        cells = [f"{succ[(t, arm)][0]}/{succ[(t, arm)][1]}" if (t, arm) in succ else "-" for t in tasks]
        pl = pooled(arm)
        L.append(f"| {LABEL.get(arm, arm)} | " + " | ".join(cells) + f" | {pl[0]}/{pl[1]} |")
    L += ["", f"**Decision rule**: {verdict}.", ""]
    L += ["## Per initial state", "", "| task | seed | pi0 | runs of 8 that succeed | oracle over noise | "
          "oracle over residuals | oracle, no look-ahead |", "|---|---|---|---:|---|---|---|"]
    yn = {True: "yes", False: "no", None: "-"}
    for t in tasks:
        for s, v in sorted(per_state[t].items()):
            L.append(f"| {t} | {s} | {yn[v.get('pi0')]} | {v.get('pass8', '-')}/{v.get('n', '-')} | "
                     f"{yn[v.get('oracle_noise')]} | {yn[v.get('oracle_resid')]} | {yn[v.get('greedy_noise')]} |")
    L += ["", "## How much the choice matters per chunk", "",
          "changed = the oracle picked a candidate other than candidate 0 (pi0's own draw, or the unmodified chunk "
          "for residuals); stage jump = the best candidate reaches a later stage (holding / success) than candidate 0; "
          "gain = best − candidate 0 score within the same stage (≈ cm closer to the goal at the end of the look-ahead).",
          "", "| arm | phase | chunks | changed | stage jump | gain median | score spread median |",
          "|---|---|---:|---:|---:|---:|---:|"]
    for (arm, ph), v in cstats.items():
        g = "-" if v["gain_median"] is None else f"{v['gain_median']:.2f}"
        sp = "-" if v["spread_median"] is None else f"{v['spread_median']:.2f}"
        L.append(f"| {LABEL[arm]} | {ph} | {v['n']} | {v['changed']:.2f} | {v['jump']:.2f} | {g} | {sp} |")
    L += ["", "## Where failures sit (failed episodes)", "", "| arm | " + " | ".join(
        ["knocked before any hold", "never reached the object", "reached, never held", "held, not placed"]) + " |",
          "|---|---:|---:|---:|---:|"]
    for arm, f in fails.items():
        L.append(f"| {LABEL.get(arm, arm)} | " + " | ".join(str(f.get(k, 0)) for k in
                 ["knocked before any hold", "never reached the object", "reached, never held",
                  "held, not placed"]) + " |")
    L += ["", "## Sanity", ""]
    for k, v in sanity.items():
        L.append(f"- {k}: same noise twice → max action difference {v['determinism']:.3g}; batched decoder vs "
                 f"backend {v['batched_vs_single']:.3g}; snapshot replay {v['replay']:.3g}")
    L.append(f"- workers' hand positions after each committed chunk: max disagreement {sync:.3g} m")
    if k1:
        L.append(f"- oracle with K = 1, no look-ahead vs pi0 alone (same noise stream): max hand difference "
                 f"{max(k1.values()):.3g} m over {len(k1)} episode(s)")
    L.append("- executed noise |z|²/n (median over episodes; prior 1 ± 0.076): " +
             ", ".join(f"{k} {v:.3f}" for k, v in typs.items()))
    L.append("- median seconds per episode (pass8 = all 8 streams): " +
             ", ".join(f"{k} {v:.0f}" for k, v in times.items()))
    (out / "summary.md").write_text("\n".join(L) + "\n")
    js = dict(success={f"{t}/{arm}": v for (t, arm), v in succ.items()}, verdict=verdict,
              per_state={str(t): {str(s): v for s, v in d.items()} for t, d in per_state.items()},
              failures=fails, chunks={f"{arm}/{ph}": v for (arm, ph), v in cstats.items()},
              sanity=sanity, sync_max=sync, k1_vs_pi0=k1, typ=typs, seconds=times)
    (out / "summary.json").write_text(json.dumps(js, indent=1))

    # ---- figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#333333", "xtick.color": "#555555",
                         "ytick.color": "#555555"})
    arms = [x for x in ARM_ORDER if any((t, x) in succ for t in tasks)]
    groups = tasks + ["pooled"]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    w = 0.8 / len(arms)
    for i, arm in enumerate(arms):
        ys, vs = [], []
        full = all((t, arm) in succ for t in tasks)          # pool only arms run on every task
        for g in groups:
            v = (pooled(arm) if full else None) if g == "pooled" else succ.get((g, arm))
            ys.append(v[0] / v[1] if v else np.nan)
            vs.append(v)
        xs = np.arange(len(groups)) + (i - (len(arms) - 1) / 2) * w
        ax.bar(xs, ys, w * 0.9, color=COLOR[arm], label=LABEL[arm], zorder=2)
        for x, y, v in zip(xs, ys, vs):
            if v:
                ax.text(x, (0 if np.isnan(y) else y) + 0.015, f"{v[0]}/{v[1]}", ha="center", va="bottom",
                        fontsize=6.5, color="#555555")
    ax.set_xticks(range(len(groups)), [f"task {g}" if g != "pooled" else "pooled" for g in groups])
    ax.set_ylabel("success rate")
    ax.set_ylim(0, 1.08)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.grid(axis="y", color="#e6e6e6", zorder=0)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    fig.savefig(out / "fig_success.png", dpi=150)
    plt.close(fig)

    oarms = [x for x in ("greedy_noise", "oracle_noise", "oracle_resid") if (x, "all") in cstats]
    if oarms:
        phases = ["far from object", "near object", "holding"]
        fig, axs = plt.subplots(1, 2, figsize=(8.5, 3.5))
        for j, (key, title) in enumerate([("changed", "share of chunks where the oracle overrode candidate 0"),
                                          ("jump", "share where the best candidate reaches a later stage")]):
            ax = axs[j]
            w = 0.8 / len(oarms)
            for i, arm in enumerate(oarms):
                ys = [cstats.get((arm, ph), {}).get(key, np.nan) for ph in phases]
                ax.bar(np.arange(3) + (i - (len(oarms) - 1) / 2) * w, ys, w * 0.9, color=COLOR[arm],
                       label=LABEL[arm], zorder=2)
            ax.set_xticks(range(3), phases, fontsize=8)
            ax.set_ylim(0, 1)
            ax.set_title(title, fontsize=9)
            ax.grid(axis="y", color="#e6e6e6", zorder=0)
        h, l = axs[0].get_legend_handles_labels()
        fig.legend(h, l, frameon=False, fontsize=8, ncol=len(oarms), loc="lower center", bbox_to_anchor=(0.5, 0))
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        fig.savefig(out / "fig_choice.png", dpi=150)
        plt.close(fig)
    print("\n".join(L))
    print("===== oracle_selection analyze wrote", out)


if __name__ == "__main__":
    main()
