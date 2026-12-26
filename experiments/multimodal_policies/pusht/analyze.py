"""pusht S6 (CPU): gates, part A and part B tables, decision, two figures.

    python -m experiments.multimodal_policies.pusht.analyze --root runs/multimodal_policies/pusht --out runs/multimodal_policies/pusht/report
"""

import argparse
import json
from math import comb
from pathlib import Path
import re

import numpy as np

OK = 0.80
GROUPS = (("both", "two sides (`both`)"), ("one-side", "one side (`one-side`)"), ("human", "original demos (`human`)"))
ARMS = (("alone", "policy alone, same noise"), ("alone, new noise", "policy alone, new noise"), ("noise", "noise push"),
        ("resid_matched", "matched residual"), ("resid_best", "best residual"), ("best8", "best of 8"), ("random", "random push"))
COL = {"alone": "#c4c4c4", "alone, new noise": "#9c9c9c", "noise": "#f47230", "resid_matched": "#8fbdf0", "resid_best": "#257de0",
       "best8": "#7a5af8", "random": "#f2c464"}


EARLY = "_k2"  # the snapshot part B ran on (ROADMAP section 10: latest step at which `both` passes G1 and G2)
EARLY_T = f"{int(EARLY[2:]) * 1000:,} steps"
STEPS = (("_k1", 1000), ("_k2", 2000), ("_k5", 5000), ("_k10", 10000), ("_k20", 20000), ("", 40000))


def sel(d, g, k="flow", suf=""):
    """Policies trained on g with the given snapshot suffix ('' = final), ordered by seed."""
    return [d[n] for n in (f"{k}_{g}_s{i}{suf}" for i in range(6)) if n in d]


def seed(b):
    return re.search(r"_s(\d+)", b["name"]).group(1)


def sign_p(k, n):
    return 1.0 if n == 0 else float(min(1.0, 2 * sum(comb(n, i) for i in range(min(k, n - k) + 1)) / 2 ** n))


def arm_key(b, arm, until=None):
    if arm.startswith("alone"):
        return arm
    u = until or (b["tuned"]["resid"][0] if arm == "resid_best" else b["tuned"]["noise"][0])
    return f"{arm}|{u}"


def obey(b, arm, until=None):
    r = b["arms"][arm_key(b, arm, until)]
    s = np.array(r["side_ok"], bool)
    return s, s & (np.array(r["best"]) >= OK), r


def compare(bs, x, y):
    """Paired difference of the main metric x - y pooled over policies, exact McNemar p, 95 % bootstrap over the 40 states."""
    X, Y = np.stack([obey(b, x)[1] for b in bs]), np.stack([obey(b, y)[1] for b in bs])
    state = np.arange(X.shape[1]) % 40
    rng, d = np.random.default_rng(0), (X.astype(float) - Y).mean(0)
    bs_ = []
    for _ in range(2000):
        k = rng.integers(0, 40, 40)
        bs_.append(np.concatenate([d[state == i] for i in k]).mean())
    a, b = int((X & ~Y).sum()), int((~X & Y).sum())
    return dict(diff=float(d.mean()), ci=np.percentile(bs_, [2.5, 97.5]).tolist(), only_x=a, only_y=b, p=sign_p(a, a + b),
                per_policy=(X.astype(float) - Y).mean(1).tolist())


def part_b(md, S, B, suf, title):
    mean = lambda v: float(np.mean(list(v)))
    key = suf or "final"
    P, Q = S["part_b"].setdefault(key, {}), S["decision"].setdefault(key, {})
    md += ["", f"## Part B: “go around on the side you would not have taken”, {title}", "",
           "Main metric: the commanded side was taken AND best coverage ≥ 0.80. 100 paired episodes per policy."]
    for g in ("both", "one-side"):
        bs = sel(B, g, suf=suf)
        if not bs:
            continue
        md += ["", f"### Trained on {dict(GROUPS)[g]}, {len(bs)} policies", "", "Tuned on separate states: " + "; ".join(
            f"seed {seed(b)}: noise {b['tuned']['noise'][1]:g} sigma ({b['tuned']['noise'][0]}), residual {b['tuned']['resid'][1]:g} px "
            f"({b['tuned']['resid'][0]}), matched {b['tuned']['matched_px']:.0f} px" for b in bs) + ".", "",
               "| arm | side taken | **side and coverage** | per seed | first chunk only / until contact | median coverage | distance from the policy's "
               "own actions (1 = its own) | jerkiness (px) | noise size z²/n |", "|---|---:|---:|---|---|---:|---:|---:|---:|"]
        P[g] = {}
        for arm, lab in ARMS:
            o = [obey(b, arm) for b in bs]
            per = [float(x[1].mean()) for x in o]
            var = None if arm.startswith("alone") else [mean(obey(b, arm, u)[1].mean() for b in bs) for u in ("first", "contact")]
            r = dict(side=mean(x[0].mean() for x in o), main=mean(per), per_seed=per, variants=var,
                     coverage=float(np.median(np.concatenate([x[2]["best"] for x in o]))), nn=float(np.median(np.concatenate([x[2]["nn"] for x in o]))),
                     jerk=mean(x[2]["jerk"] for x in o), typ=mean(x[2]["typ"] for x in o))
            P[g][arm] = r
            md.append(f"| {lab} | {r['side']:.2f} | **{r['main']:.2f}** | {' / '.join(f'{x:.2f}' for x in per)} | "
                      + ("–" if var is None else f"{var[0]:.2f} / {var[1]:.2f}") + f" | {r['coverage']:.2f} | {r['nn']:.2f} | {r['jerk']:.1f} | {r['typ']:.2f} |")
        Q[g] = {f"{x} - {y}": compare(bs, x, y) for x, y in
                (("noise", "resid_best"), ("noise", "resid_matched"), ("best8", "noise"), ("noise", "random"), ("best8", "resid_best"))}
    md += ["", "Paired differences of the main metric (points), 95 % interval over the 40 states, exact McNemar p:", "",
           "| comparison | " + " | ".join(f"`{g}`" for g in Q) + " |", "|---|" + "---|" * len(Q)]
    for k in next(iter(Q.values())):
        md.append(f"| {k} | " + " | ".join(f"{100 * x['diff']:+.0f} ({100 * x['ci'][0]:+.0f} to {100 * x['ci'][1]:+.0f}), p = {x['p']:.2g}"
                                           for x in (Q[g][k] for g in Q)) + " |")
    ctl, ctl_name = Q.get("one-side", {}), "`one-side` at the same step"
    if suf:                                                     # ROADMAP section 10: the early `one-side` policies still have both modes
        fin = sel(B, "one-side", suf="")
        ctl, ctl_name = ({"noise - resid_best": compare(fin, "noise", "resid_best")} if fin else {}), "final `one-side`"
    n, o = Q["both"]["noise - resid_best"], ctl.get("noise - resid_best")
    if o:
        md += ["", f"One-mode control ({ctl_name}): noise - resid_best {100 * o['diff']:+.0f} points, p = {o['p']:.2g}."]
    gain1, v = bool(o and o["diff"] >= .2 and o["p"] < .05), []
    if n["diff"] >= .2 and n["p"] < .05 and not gain1:
        v.append("the noise push wins exactly when the policy has modes")
    elif n["diff"] >= .2 and n["p"] < .05:
        v.append("the noise push wins on both kinds of data, so the win is not specific to modes")
    elif abs(n["diff"]) <= .1:
        v.append("the noise push does no better than a residual")
    elif n["diff"] < -.1:
        v.append("the noise push does worse than a residual")
    if Q["both"]["best8 - noise"]["diff"] >= .1:
        v.append("selecting among samples beats pushing the noise")
    S.setdefault("verdict", {})[key] = "; ".join(v) or "mixed (no rule met)"
    md += ["", f"**By the thresholds of section 6: {S['verdict'][key]}.**"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="runs/multimodal_policies/pusht")
    p.add_argument("--out", default="runs/multimodal_policies/pusht/report")
    a = p.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise SystemExit(f"{out}/summary.json exists; use a new --out")
    A = {f.stem: json.load(open(f)) for f in sorted((root / "part_a").glob("*.json"))}
    B = {f.stem: json.load(open(f)) for f in sorted((root / "part_b").glob("*.json"))}
    info = json.load(open(root / "data/info.json"))
    M = {r["name"]: r for r in map(json.loads, open(root / "memorize.jsonl"))} if (root / "memorize.jsonl").exists() else {}
    of = sel
    S = dict(part_a={}, gates={}, part_b={}, decision={})
    mean = lambda v: float(np.mean(list(v)))
    md = ["# pusht: noise steering against an action residual when the data has two modes (Push-T)", "",
          f"{info['n_demos']} human demos ({info['train']} train); state input; flow policy of 19 M parameters. Values are means over training "
          "seeds (3 for `both` and `one-side`, 1 for the others).", "", "## Part A: are the modes there, and are they in the noise?", "",
          "| | " + " | ".join(n for _, n in GROUPS) + " | regression on `both` |", "|---|" + "---:|" * 4]
    cols = [of(A, g) for g, _ in GROUPS] + [of(A, "both", "regress")]

    def row(label, fn, fmt="{:.2f}"):
        v = []
        for c in cols:
            try:
                x = [fn(r) for r in c]
                v.append(mean(x) if x and None not in x else None)
            except KeyError:
                v.append(None)
        S["part_a"][label] = v
        md.append(f"| {label} | " + " | ".join("–" if x is None else fmt.format(x) for x in v) + " |")
    md.append("| policies | " + " | ".join(str(len(c)) for c in cols) + " |")
    sym = lambda r: r["sides"]["sym"]
    row("best coverage on 50 random starts (demos: 0.90)", lambda r: r["g1"]["mean_best"])
    row("random starts with coverage ≥ 0.80", lambda r: r["g1"]["ge80"])
    row("symmetric states: rollouts on the positive side", lambda r: sym(r)["pooled_pos"])
    row("… on the negative side", lambda r: sym(r)["pooled_neg"])
    row("… no clear side", lambda r: sym(r)["none"])
    row("symmetric states where the rarer side has ≥ 25 %", lambda r: sym(r)["states_min25"])
    for k in (5, 10, 20, 40):
        row(f"same, pusher {k} px off the axis", lambda r, k=k: r["sides"][f"shift{k}"]["states_min25"])
    row("first chunk heads to one side, rollout ends on the other", lambda r: sym(r)["switch"])
    row("states with two clusters beyond a Gaussian, symmetric", lambda r: np.mean([x["two"] for x in r["sym"]["rows"]]))
    row("states with two clusters beyond a Gaussian, ordinary", lambda r: np.mean([x["two"] for x in r["ordinary"]["rows"]]))
    row("noise share of action variance, symmetric", lambda r: np.mean(r["sym"]["share"]))
    row("noise share of action variance, ordinary", lambda r: np.mean(r["ordinary"]["share"]))
    row("spread of the 8th target (sd, px), symmetric", lambda r: np.median([x["end_sd"] for x in r["sym"]["rows"]]), "{:.0f}")
    row("spread of the 8th target (sd, px), ordinary", lambda r: np.median([x["end_sd"] for x in r["ordinary"]["rows"]]), "{:.0f}")
    row("R² of the linear (Jacobian) prediction, symmetric", lambda r: np.median([x["r2"] for x in r["sym"]["rows"]]))
    row("R² of the linear (Jacobian) prediction, ordinary", lambda r: np.median([x["r2"] for x in r["ordinary"]["rows"]]))
    row("side read from the noise: AUC (0.5 = chance)", lambda r: r["probe"]["auc_median"])
    row("share of symmetric states with both sides in ≥ 5 % of the samples", lambda r: r["probe"]["states"] / 40)
    g1 = {g: mean(r["g1"]["mean_best"] for r in of(A, g)) for g in ("human", "both", "one-side")}
    both25 = mean(sym(r)["states_min25"] for r in of(A, "both"))
    rare = mean(min(sym(r)["pooled_neg"], sym(r)["pooled_pos"]) for r in of(A, "one-side"))
    S["gates"] = dict(G1=bool(g1["human"] >= OK and g1["both"] >= OK), G1_values=g1, G2_both=bool(both25 >= .5), both_states=both25,
                      G2_one=bool(rare <= .05), one_side_rare=rare)
    pf = lambda x: "pass" if x else "FAIL"
    md += ["", f"- G1 (coverage ≥ 0.80 for `human` and `both`): **{pf(S['gates']['G1'])}** ({g1['human']:.2f}, {g1['both']:.2f})",
           f"- G2 (`both`: rarer side ≥ 25 % at half of the symmetric states): **{pf(S['gates']['G2_both'])}** ({both25:.2f})",
           f"- G2 (`one-side`: rarer side ≤ 5 % of rollouts): **{pf(S['gates']['G2_one'])}** ({rare:.3f})"]
    md += ["", "## When are the modes lost? `both` policies along training (mean over seeds)", "",
           "| training steps | policies | best coverage | states with both sides ≥ 25 % | two clusters beyond a Gaussian | noise share, symmetric | noise share, ordinary | "
           "R² linear, symmetric | error on training windows (px) | error on held-out windows (px) | spread over noises, held-out (px) |", "|---:|" + "---:|" * 10]
    S["course"] = []
    for suf, n in STEPS:
        c, m = sel(A, "both", suf=suf), sel(M, "both", suf=suf)
        if not c:
            continue
        r = dict(step=n, n=len(c), coverage=[x["g1"]["mean_best"] for x in c], both_sides=[sym(x)["states_min25"] for x in c],
                 two=mean(np.mean([q["two"] for q in x["sym"]["rows"]]) for x in c), share_sym=mean(np.mean(x["sym"]["share"]) for x in c),
                 share_ord=mean(np.mean(x["ordinary"]["share"]) for x in c), r2=mean(np.median([q["r2"] for q in x["sym"]["rows"]]) for x in c),
                 train_err=mean(x["train"]["error"] for x in m) if m else None, held_err=mean(x["held"]["error"] for x in m) if m else None,
                 spread=mean(x["held"]["spread"] for x in m) if m else None, pass_g1=mean(x["g1"]["mean_best"] for x in c) >= OK,
                 pass_g2=mean(sym(x)["states_min25"] for x in c) >= .5)
        S["course"].append(r)
        f = lambda v: "–" if v is None else f"{v:.1f}"
        md.append(f"| {n} | {r['n']} | {mean(r['coverage']):.2f} | {mean(r['both_sides']):.2f} | {r['two']:.2f} | {r['share_sym']:.2f} | {r['share_ord']:.2f} | "
                  f"{r['r2']:.2f} | {f(r['train_err'])} | {f(r['held_err'])} | {f(r['spread'])} |")
    one2 = sel(A, "one-side", suf=EARLY)
    if one2:
        S["one_side_early"] = dict(coverage=mean(x["g1"]["mean_best"] for x in one2), rare=mean(min(sym(x)["pooled_neg"], sym(x)["pooled_pos"]) for x in one2), n=len(one2))
        md += ["", f"`one-side` at {EARLY_T} ({len(one2)} policies): best coverage {S['one_side_early']['coverage']:.2f}, rarer side {S['one_side_early']['rare']:.3f} of rollouts."]
    for suf, title in ((EARLY, f"policies that still have both modes ({EARLY_T}, post hoc)"), ("", "final policies (40,000 steps)")):
        if sel(B, "both", suf=suf):
            part_b(md, S, B, suf, title)
    md += ["", "## Sanity", "", "- same noise twice: max difference " + ", ".join(f"{n} {r['det']:.2g}" for n, r in A.items()), "",
           "![](fig_modes.png)", "", "![](fig_steer.png)"]
    figures(root, out, A, S)
    (out / "summary.json").write_text(json.dumps(S, indent=1))
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def draw_t(ax, x, y, t, **k):
    from matplotlib.patches import Polygon
    R = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    V = np.array([(-60, 0), (60, 0), (60, 30), (15, 30), (15, 120), (-15, 120), (-15, 30), (-60, 30)], float)
    ax.add_patch(Polygon(V @ R + [x, y], **k))


def figures(root, out, A, S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "axes.titlesize": 10})
    P, N = "#f47230", "#257de0"
    show = [(n, t) for n, t in ((f"flow_both_s1{EARLY}", f"both sides, {EARLY_T}"), ("flow_both_s1", "both sides, 40,000 steps"),
                                (f"flow_one-side_s1{EARLY}", f"one side, {EARLY_T}"), ("regress_both_s0", "regression, both sides")) if n in A]
    fig, ax = plt.subplots(2, len(show), figsize=(3.6 * len(show), 7.2), squeeze=False)
    for j, (n, t) in enumerate(show):
        z = np.load(root / "part_a" / f"{n}.npz")
        for i, st in enumerate((0, 1)):
            a, s0 = ax[i, j], z["paths"][st][0, 0]
            draw_t(a, 256, 256, np.pi / 4, fc="#d9f2e3", ec="none")
            draw_t(a, *s0[2:5], fc="#8a8a8a", ec="none", alpha=.75)
            for q, p in enumerate(z["paths"][st]):
                c = int(z["contact"][st][q])
                e = c + 2 if c >= 0 else len(p)
                a.plot(p[:e, 0], p[:e, 1], color=P if z["turn_sym"][st][q] > 0 else N, lw=.8, alpha=.5)
            a.plot(*s0[:2], "o", color="#191919", ms=6)
            a.plot([0, 512], [512, 0], color="#bbbbbb", lw=.8, ls=":")
            a.set(xlim=(0, 512), ylim=(512, 0), aspect="equal", xticks=[], yticks=[])
            for sp in a.spines.values():
                sp.set_visible(True), sp.set_color("#cccccc")
            if i == 0:
                a.set_title(t)
    ax[0, 0].set_ylabel("symmetric state 1")
    ax[1, 0].set_ylabel("symmetric state 2")
    fig.text(.01, .012, "Pusher path (dot = start) until it first touches the grey T, one line per noise. Orange / blue: the two ways around. "
             "Green: goal. Dotted: mirror axis.", fontsize=8.5, color="#555555")
    fig.tight_layout(rect=(0, .03, 1, 1))
    fig.savefig(out / "fig_modes.png", dpi=140)
    plt.close(fig)
    if EARLY not in S["part_b"]:
        return
    fig = plt.figure(figsize=(13.5, 12))
    gs = fig.add_gridspec(3, 2, height_ratios=(1, 1.1, .9), width_ratios=(1, 1))
    a, c = fig.add_subplot(gs[0, 0]), S["course"]
    x = [r["step"] for r in c]
    cv, bo = [np.array([np.mean(r[k]) for r in c]) for k in ("coverage", "both_sides")]
    a.plot(x, cv, "-o", color="#00a383", lw=2, label="best coverage (task performance)")
    a.plot(x, bo, "-o", color="#f47230", lw=2, label="states where both sides appear (≥ 25 %)")
    a.plot(x, [r["share_sym"] for r in c], "--o", color="#7a5af8", lw=2, ms=4, label="noise share of action variance, symmetric states")
    for r in c:
        a.scatter([r["step"]] * r["n"], r["both_sides"], s=10, color="#f47230", alpha=.5)
        a.scatter([r["step"]] * r["n"], r["coverage"], s=10, color="#00a383", alpha=.5)
    a.set_title("(a) Training on two-sided data: performance stays, modes go")
    b = fig.add_subplot(gs[0, 1])
    if c[0]["held_err"] is not None:
        b.plot(x, [r["train_err"] for r in c], "-o", color="#257de0", lw=2, label="error on training observations")
        b.plot(x, [r["held_err"] for r in c], "-o", color="#191919", lw=2, label="error on held-out observations")
        b.plot(x, [r["spread"] for r in c], "--o", color="#f47230", lw=2, label="spread over noises, held-out")
    b.set_yscale("log")
    b.set_ylabel("px (log)")
    b.set_title("(b) Memorising: the noise spread vanishes, the real error does not")
    for q in (a, b):
        q.set_xscale("log")
        q.set_xticks(x, [f"{v // 1000}k" for v in x])
        q.minorticks_off() if q is a else None
        q.set_xlabel("training steps")
        q.grid(color="#ececec")
        q.legend(frameon=False, fontsize=8)
    a.set_ylim(0, 1.05)
    a, w = fig.add_subplot(gs[1, :]), .12
    cells = [(k, g) for k in (EARLY, "final") if k in S["part_b"] for g in ("both", "one-side") if g in S["part_b"][k]]
    lab = {(EARLY, "both"): f"{EARLY_T}, both sides\n(both ways at most states)", (EARLY, "one-side"): f"{EARLY_T}, one side\n(both ways at some states)",
           ("final", "both"): "40,000 steps, both sides\n(one way per state)", ("final", "one-side"): "40,000 steps, one side\n(one way per state)"}
    for j, (arm, t) in enumerate(ARMS):
        for i, (k, g) in enumerate(cells):
            r, p = S["part_b"][k][g][arm], i + (j - 3) * w
            a.bar(p, r["main"], w * .9, color=COL[arm], label=t if i == 0 else None, zorder=2)
            a.scatter([p] * len(r["per_seed"]), r["per_seed"], s=9, color="#191919", zorder=3)
            a.text(p, max(r["per_seed"] + [r["main"]]) + .02, f"{r['main']:.2f}", ha="center", fontsize=8)
    a.set_xticks(range(len(cells)), [lab[q] for q in cells])
    a.set_ylim(0, 1.1)
    a.set_ylabel("commanded side taken and coverage ≥ 0.80")
    a.set_title("(c) Told to go around the other way: noise against residual (dots: training seeds)")
    a.grid(axis="y", color="#ececec")
    a.set_axisbelow(True)
    a.legend(frameon=False, fontsize=8, ncol=7, loc="upper center", bbox_to_anchor=(.5, -.15))
    a = fig.add_subplot(gs[2, :])
    for j, (arm, _) in enumerate(ARMS):
        for i, (k, g) in enumerate(cells):
            v, q = S["part_b"][k][g][arm]["nn"], i + (j - 3) * w
            a.bar(q, v, w * .9, color=COL[arm], zorder=2)
            a.text(q, v * 1.06, f"{v:.1f}", ha="center", fontsize=8)
    a.axhline(1, color="#333", lw=1, ls=":", zorder=1)
    a.set_yscale("log")
    a.set_ylim(.5, None)
    a.set_xticks(range(len(cells)), [lab[q] for q in cells])
    a.set_ylabel("distance to the nearest own action\n(1 = a fresh sample of the policy, log)")
    a.set_title("(d) Does the steered action still look like one of the policy's own?")
    a.grid(axis="y", color="#ececec")
    a.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out / "fig_steer.png", dpi=140)


if __name__ == "__main__":
    main()
