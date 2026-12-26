"""retarget_rl, placement evaluation of the direction-command runs (DESIGN_direction_commands.md, last section): tables, paired tests and a figure (CPU).

    analyze experiments.mapper_vs_frs.retarget_rl.analyze_place --run runs/mapper_vs_frs/retarget_rl/place --out runs/mapper_vs_frs/retarget_rl/place/report

Two read-outs of the same grasp phase:
  steered  = the commander keeps steering after the lift, to 16 cm above the basket (the pre-registered main arms);
  handoff  = nothing after the lift: pi0 alone carries and releases (the "no steering after the lift" variants;
             the two DSRL ones and scaled residual 0.53 were added after the first full run, amendment 2).
Drops and failure categories are recomputed from the per-chunk trace for every arm (the in-run drop counter is only
updated while the commander runs, so it reads 0 in the handoff arms).
"""

import argparse
import json
from math import comb, sqrt
from pathlib import Path

import numpy as np

MAIN = ("pi0", "plaindsrl", "frs", "frsdsrl", "mapper", "mapperdsrl", "residual", "residual053")
VARIANTS = (("frsdsrloff", "frsdsrl"), ("mapperdsrloff", "mapperdsrl"), ("plaindsrloff", "plaindsrl"),
            ("frsnocarry", "frs"), ("mappernocarry", "mapper"), ("residualnocarry", "residual"),
            ("frsdsrlnocarry", "frsdsrl"), ("mapperdsrlnocarry", "mapperdsrl"), ("residual053nocarry", "residual053"))
# main arm -> the arm with nothing after the lift (pi0 has no steering at all; plain DSRL has no centre, so actor off = nothing)
HANDOFF = {"pi0": "pi0", "plaindsrl": "plaindsrloff", "frs": "frsnocarry", "frsdsrl": "frsdsrlnocarry", "mapper": "mappernocarry",
           "mapperdsrl": "mapperdsrlnocarry", "residual": "residualnocarry", "residual053": "residual053nocarry"}
LABEL = {"pi0": "pi0 alone", "plaindsrl": "plain DSRL", "frs": "paper FRS", "frsdsrl": "paper FRS + DSRL", "mapper": "mapper",
         "mapperdsrl": "mapper + DSRL", "residual": "residual (translation replaced)", "residual053": "scaled residual 0.53",
         "frsdsrloff": "paper FRS + DSRL, actor off after the lift", "mapperdsrloff": "mapper + DSRL, actor off after the lift",
         "plaindsrloff": "plain DSRL, actor off after the lift", "frsnocarry": "paper FRS, nothing after the lift",
         "mappernocarry": "mapper, nothing after the lift", "residualnocarry": "residual, nothing after the lift",
         "frsdsrlnocarry": "paper FRS + DSRL, nothing after the lift", "mapperdsrlnocarry": "mapper + DSRL, nothing after the lift",
         "residual053nocarry": "scaled residual 0.53, nothing after the lift"}
PAIRS = (("mapperdsrl", "frsdsrl", "primary"), ("frsdsrl", "frs", ""), ("mapperdsrl", "mapper", ""), ("plaindsrl", "pi0", ""),
         ("mapper", "frs", ""), ("frs", "residual", ""), ("mapper", "residual", ""), ("frs", "residual053", ""),
         ("mapper", "residual053", ""), ("residual", "residual053", ""), ("frsdsrl", "plaindsrl", ""), ("mapperdsrl", "plaindsrl", ""))
TARGETS = ("cream_cheese_1", "ketchup_1", "tomato_sauce_1")
HOLD_CM, LIFT_CM, NEAR_CM, HIGH_CM = 12.0, 3.0, 10.0, 20.0   # place_eval's holding test; "at the basket"; "carried high"
CATS = ("placed", "dropped on the way", "let go at the basket, not in", "still holding at step 400",
        "other object lifted", "not lifted")


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def held(t, z0):
    """Trace row t = [step, stage+phase, on, gripper, hand xyz, object xyz] (cm): place_eval's holding test."""
    return np.linalg.norm(np.subtract(t[4:7], t[7:10])) < HOLD_CM and t[9] - z0 > LIFT_CM


def carry(e):
    """Per-episode carry facts from the trace (chunk ends, every 8 steps; body origins)."""
    tr, c = e["trace"], np.asarray(e["cont0"])
    z0 = tr[0][9]
    rows = [t for t in tr if t[1][0] == "c"]
    rel = []   # x/y distance (cm) from the basket at the last chunk end the object was held, each time it left the hand
    for p, t in zip(tr, tr[1:]):
        if p[1][0] == "c" and t[1][0] == "c" and held(p, z0) and not held(t, z0) and not (e["placed"] and t is tr[-1]):
            rel.append(float(np.linalg.norm(np.asarray(p[7:9]) - c[:2])))
    peak = max((t[9] - c[2] for t in rows), default=float("nan"))
    return dict(rel=rel, peak=peak, held_end=bool(rows) and held(tr[-1], z0))


def why(e):
    if e["placed"]:
        return "placed"
    if not e["named_lift"]:
        return "not lifted" if e["lifted"] is None else "other object lifted"
    k = carry(e)
    if k["held_end"]:
        return "still holding at step 400"
    if k["rel"] and k["rel"][-1] < NEAR_CM:
        return "let go at the basket, not in"
    return "dropped on the way"


def load(run):
    R = {}
    for d in sorted(Path(run).iterdir()):
        if (d / "summary.json").exists() and (d / "episodes.jsonl").exists():
            R[d.name] = dict(S=json.loads((d / "summary.json").read_text()),
                             E={(e["seed"], e["target"]): e for e in map(json.loads, open(d / "episodes.jsonl"))})
    return R


def stats(r):
    E = list(r["E"].values())
    lifted = [e for e in E if e["named_lift"]]
    peaks = [carry(e)["peak"] for e in lifted]
    return dict(n=len(E), k=sum(e["placed"] for e in E), lift=len(lifted),
                steps=[e["placed_t"] for e in E if e["placed"]],
                away=int(sum(any(d >= NEAR_CM for d in carry(e)["rel"]) for e in lifted)),
                peak=float(np.median(peaks)) if peaks else float("nan"), high=int(sum(p >= HIGH_CM for p in peaks)),
                tg=" · ".join(str(sum(e["placed"] for e in E if e["target"] == t)) for t in TARGETS))


def row(a, r):
    s, S = stats(r), r["S"]
    lo, hi = wilson(s["k"], s["n"])
    return (f"| {LABEL.get(a, a)} | **{s['k']}/{s['n']}** ({lo:.2f}–{hi:.2f}) | {s['tg']} | {S['named_lift_304']} | {s['lift']} | "
            f"{s['k']}/{s['lift']} | {np.median(s['steps']) if s['steps'] else '–'} | {s['away']} | {s['peak']:.1f} | "
            f"{s['high']}/{s['lift']} | {S['soup_in']} |")


def paired(R, x, y):
    ks = sorted(set(R[x]["E"]) & set(R[y]["E"]))
    b = sum(R[x]["E"][k]["placed"] and not R[y]["E"][k]["placed"] for k in ks)
    c = sum(R[y]["E"][k]["placed"] and not R[x]["E"][k]["placed"] for k in ks)
    return ks, b, c, mcnemar(b, c)


def pair_table(R, f, title):
    L = ["", title, "", "| | first − second | first | second | first only / second only | p |", "|---|---|---:|---:|---:|---:|"]
    J = {}
    for x, y, tag in PAIRS:
        x2, y2 = f(x), f(y)
        if x2 in R and y2 in R:
            ks, b, c, pv = paired(R, x2, y2)
            J[f"{x2} - {y2}"] = dict(only_first=b, only_second=c, p=pv)
            L.append(f"| {tag} | {LABEL[x]} − {LABEL[y]} | {sum(R[x2]['E'][k]['placed'] for k in ks)} | "
                     f"{sum(R[y2]['E'][k]['placed'] for k in ks)} | {b} / {c} | {pv:.3f} |")
    return L, J


def figure(R, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ms = [m for m in MAIN if m in R]
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    w, ink, sub = 0.36, "#191919", "#666666"
    for i, m in enumerate(ms):
        n = R[m]["S"]["n"]
        lift = R[m]["S"]["named_lift"]
        ax.bar(i, lift / n, width=2 * w + 0.12, color="#e6e6e6", zorder=1, label="named object lifted" if i == 0 else None)
        ax.text(i, lift / n + 0.012, f"lifted {lift}", ha="center", va="bottom", fontsize=7, color=sub)
        for j, (arm, col, lab) in enumerate(((m, "#257de0", "in the basket: steered to the basket after the lift"),
                                             (HANDOFF[m], "#f47230", "in the basket: pi0 alone after the lift"))):
            if arm not in R:
                continue
            k = R[arm]["S"]["placed"]
            x = i + (j - 0.5) * w
            ax.bar(x, k / n, width=w, color=col, edgecolor="white", linewidth=1.5, zorder=2,
                   label=lab if i == 0 else None)
            ax.text(x, k / n + 0.012, str(k), ha="center", va="bottom", fontsize=8, color=ink, zorder=3)
    ax.set_xticks(range(len(ms)), [LABEL[m] for m in ms], rotation=20, ha="right", fontsize=8.5, color=ink)
    ax.set(ylim=(0, 1.08), ylabel="share of 30 episodes")
    ax.set_title("Direction-command runs re-evaluated: named object into the basket (n = 30 per bar, one RL seed)",
                 loc="left", fontsize=10, color=ink)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(axis="y", color="#ececec", zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=sub)
    fig.tight_layout()
    fig.savefig(out / "fig_place.png", dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="runs/mapper_vs_frs/retarget_rl/place")
    p.add_argument("--out", default="runs/mapper_vs_frs/retarget_rl/place/report")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    R = load(a.run)
    every = [*MAIN, *(v for v, _ in VARIANTS)]
    head = ("| Arm | In the basket (95 % CI) | Cream cheese · ketchup · tomato sauce | Lifted ≤ 304 steps (old metric) | Lifted ≤ 400 | "
            "In basket / lifted | Median steps to the basket | Lifted episodes with a drop away from the basket | "
            "Peak object height while carried (median, cm above the basket origin) | Carried ≥ 20 cm | Alphabet soup in the basket |")
    L = ["# retarget_rl, placement evaluation of the direction-command runs: the named object put into the basket", "",
         "pi0-LIBERO, libero_90 task 46 (told \"alphabet soup\"), targets cream cheese / ketchup / tomato sauce × initial states 140–149 (n = 30 per arm), "
         "direction-only commands, the trained actors of the direction-command runs (ep800, one RL seed). Until the named object is lifted the episode is the same as "
         "in those runs. After it, **steered**: the commander points 16 cm above the basket (the container phase of frs_vs_residual; the pre-registered main arms); "
         "**handoff**: nothing after the lift, pi0 alone carries and releases. Success = LIBERO's In(object, basket), within 400 steps.", "",
         "Trace-based columns use the per-chunk trace (every 8 steps, body origins): a drop = the object stops being held "
         f"(hand ≥ {HOLD_CM:.0f} cm from it or < {LIFT_CM:.0f} cm above its start) while carried; \"away from the basket\" = ≥ {NEAR_CM:.0f} cm "
         "from the basket centre in x/y at the last held chunk end. The basket wall top is about 15 cm above the basket origin.", "",
         "## Steered to the basket after the lift (main arms)", "", head, "|---|---|---|" + "---:|" * 8]
    L += [row(x, R[x]) for x in MAIN if x in R]
    J = {x: dict(placed=R[x]["S"]["placed"], n=R[x]["S"]["n"], named_lift=R[x]["S"]["named_lift"],
                 named_lift_304=R[x]["S"]["named_lift_304"], sanity=R[x]["S"]["sanity"],
                 **{k: v for k, v in stats(R[x]).items() if k in ("away", "peak", "high")}) for x in R}
    L += ["", "## Handoff: nothing after the lift (pi0 alone carries and releases)", "", head, "|---|---|---|" + "---:|" * 8]
    L += [row(HANDOFF[x], R[HANDOFF[x]]) for x in MAIN if HANDOFF[x] in R]
    L += ["", "## Steered vs handoff, per method (same grasp phase, same 30 episodes)", "",
          "| Method | Lifted | In basket, steered | In basket, handoff | steered only / handoff only | p | Peak height steered / handoff (cm) |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    J["steered_vs_handoff"] = {}
    for m in MAIN:
        h = HANDOFF[m]
        if m in R and h in R and h != m:
            ks, b, c, pv = paired(R, m, h)
            J["steered_vs_handoff"][m] = dict(steered=R[m]["S"]["placed"], handoff=R[h]["S"]["placed"], only_steered=b, only_handoff=c, p=pv)
            L.append(f"| {LABEL[m]} | {R[m]['S']['named_lift']} | {R[m]['S']['placed']} | {R[h]['S']['placed']} | {b} / {c} | {pv:.3f} | "
                     f"{stats(R[m])['peak']:.1f} / {stats(R[h])['peak']:.1f} |")
    L += ["", "pi0 alone has no steering at all, so its two read-outs are the same run."]
    T, J["pairs"] = pair_table(R, lambda x: x, "## Paired comparisons, steered (in the basket; exact McNemar on the 30 shared episodes)")
    L += T
    T, J["pairs_handoff"] = pair_table(R, lambda x: HANDOFF[x], "## Paired comparisons, handoff (in the basket; exact McNemar)")
    L += T
    L += ["", "## Other variants after the lift (against the main arm, same 30 episodes)", "",
          "Same grasp phase = share of the 30 episodes where the variant and its main arm first lift the same object at the same step (must be 1.00).", "",
          "| Variant | In the basket | Main arm | Variant only / main only | p | Same grasp phase |", "|---|---:|---:|---:|---:|---:|"]
    J["variants"] = {}
    for v, m in VARIANTS:
        if v in R and m in R:
            ks, b, c, pv = paired(R, v, m)
            J["variants"][f"{v} - {m}"] = dict(only_first=b, only_second=c, p=pv)
            same = np.mean([(R[v]["E"][k]["lifted"], R[v]["E"][k]["first_lift"]) == (R[m]["E"][k]["lifted"], R[m]["E"][k]["first_lift"]) for k in ks])
            L.append(f"| {LABEL[v]} | {sum(R[v]['E'][k]['placed'] for k in ks)}/{len(ks)} | "
                     f"{sum(R[m]['E'][k]['placed'] for k in ks)}/{len(ks)} | {b} / {c} | {pv:.3f} | {same:.2f} |")
    L += ["", "## Where the episodes end (from the trace)", "",
          f"Last time the object left the hand: ≥ {NEAR_CM:.0f} cm from the basket centre in x/y = \"dropped on the way\", closer = \"let go at the basket, not in\".", "",
          "| Arm | " + " | ".join(CATS) + " |", "|---|" + "---:|" * len(CATS)]
    J["outcomes"] = {}
    for x in every:
        if x in R:
            w = [why(e) for e in R[x]["E"].values()]
            J["outcomes"][x] = {c: w.count(c) for c in CATS}
            L.append(f"| {LABEL[x]} | " + " | ".join(str(w.count(c)) for c in CATS) + " |")
    L += ["", "## Sanity", "",
          "| Arm | same noise twice | old grasp evaluation repeated: same lift step / same lift outcome (n) | old named lifts | In(alphabet soup) = env success |",
          "|---|---:|---:|---:|---:|"]
    for x in every:
        if x not in R:
            continue
        s = R[x]["S"]["sanity"]
        same = "–" if s["ref_same_grasp"] is None else f"{s['ref_same_grasp']:.2f} / {s.get('ref_same_outcome', float('nan')):.2f}"
        L.append(f"| {LABEL.get(x, x)} | {s['determinism']:.3g} | {same} ({s['ref_n']}) | "
                 f"{s['ref_named_lift'] if s['ref_n'] else '–'} | {s['predicate_agree']:.3f} |")
    L += ["", "DSRL arms: the old evaluation called the actor on a batch of episodes; this one calls it one episode at a time, and the "
          "torch CPU actor's output differs by up to 7e-7 with the batch size, which long episodes amplify (DESIGN_direction_commands.md, amendment 1). "
          "Arms without an actor repeat the old grasp evaluation exactly."]
    missing = [x for x in every if x not in R]
    if missing:
        L += ["", "Not run (yet): " + ", ".join(LABEL[x] for x in missing) + "."]
    figure(R, out)
    L += ["", "![placement](fig_place.png)", ""]
    (out / "summary.md").write_text("\n".join(L) + "\n")
    (out / "summary.json").write_text(json.dumps(J, indent=1) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
