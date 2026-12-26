"""avoiding S5 (CPU): gates, part A over training, part B tables, decision, figures.

    python -m experiments.multimodal_policies.avoiding.analyze --root runs/multimodal_policies/avoiding --out runs/multimodal_policies/avoiding/report
"""

import argparse
import json
from pathlib import Path
import re

import numpy as np

from experiments.multimodal_policies.avoiding.choose import G1, G2, STEPS, choose, table
from experiments.multimodal_policies.avoiding.data import load_demos
from experiments.multimodal_policies.avoiding.sim import LEVEL_Y, OBST

ARMS = (("alone", "policy alone, same noise"), ("new", "policy alone, new noise"), ("noise", "noise push (≤ 2 sigma)"),
        ("noise_any", "noise push, any size"), ("random", "random push"), ("best8", "best of 8"), ("matched", "matched residual"),
        ("jump", "residual, jump"), ("ramp", "residual, ramp"), ("ctrl", "residual, controller"), ("best_resid", "**best residual**"))
COL = {"alone": "#c4c4c4", "new": "#9c9c9c", "noise": "#f47230", "noise_any": "#b8430f", "random": "#f2c464", "best8": "#7a5af8",
       "matched": "#8fbdf0", "jump": "#5aa0e8", "ramp": "#3f8be0", "ctrl": "#1f6fd0", "best_resid": "#0b3f8a"}
ROWS = ("row 1", "row 2", "row 3")
UNIT = dict(noise="sigma", noise_any="sigma", jump="cm", ramp="cm", ctrl="cm/step", matched="cm", best8="")


def seed(b):
    return int(re.search(r"_s(\d+)", b["name"]).group(1))


def arm(b, k):
    """Per-episode records of arm k in the fixed order (cell, stream). best_resid: per timing, the residual chosen on calibration."""
    if k == "alone":
        return [dict(m, obey=False, success=True, collided=False, speed=None, lag=None, nn_cm=None, typ=None) for m in b["arms"]["new"]]
    if k == "best_resid":
        return [b["arms"][b["tuned"][m["timing"]]["best_resid"]][i] for i, m in enumerate(b["arms"]["new"])]
    return b["arms"][k]


def main_metric(ms, sel=lambda m: True):
    v = [m["obey"] and m["success"] for m in ms if sel(m)]
    return float(np.mean(v)) if v else float("nan")


def compare(bs, x, y, sel=lambda m: True):
    """Paired difference x - y of the main metric; 95 % bootstrap over (seed, stream) units; per-seed values."""
    units, per = [], []
    for b in bs:
        X, Y, d = arm(b, x), arm(b, y), {}
        for mx, my in zip(X, Y):
            if sel(mx):
                d.setdefault(mx["stream"], []).append(float(mx["obey"] and mx["success"]) - float(my["obey"] and my["success"]))
        units += list(d.values())
        per.append(float(np.mean(np.concatenate(list(d.values())))) if d else float("nan"))
    rng, allv = np.random.default_rng(0), [np.array(u) for u in units]
    boot = [np.concatenate([allv[i] for i in rng.integers(0, len(allv), len(allv))]).mean() for _ in range(2000)]
    return dict(diff=float(np.concatenate(allv).mean()), ci=np.percentile(boot, [2.5, 97.5]).tolist(), per_seed=per, n=int(sum(len(u) for u in allv)))


def verdict(c):
    d, (lo, hi), per = c["diff"], c["ci"], c["per_seed"]
    if d >= .2 and lo > 0 and all(p > 0 for p in per):
        return "noise steering is the better knob when crossing between routes is punished"
    if abs(d) <= .1:
        return "no advantage for the noise push over the best residual"
    if d <= -.1:
        return "the residual is the better knob"
    return "mixed (no rule met)"


def setting(b, t, k):
    q = b["tuned"][t][k]
    if k == "best8":
        return q[0]
    v = q[1] * (1 if k.startswith("noise") else 100)
    return f"{v:.3g} {UNIT[k]} ({q[0]})"


def part_b(md, S, bs, title):
    med = lambda k, f: float(np.median([m[f] for b in bs for m in arm(b, k) if m.get(f) is not None] or [np.nan]))
    md += ["", f"## Part B: {title}", "", f"{len(bs)} policies, {len(bs[0]['arms']['new'])} paired episodes each (3 rows × 2 timings × "
           f"{len(bs[0]['arms']['new']) // 6} noise streams). Main metric: the commanded gap is taken AND the goal is reached without a collision.", "",
           "| arm | **all** | per seed | early | late | commanded gap taken | collision | peak hand speed (cm / step) | peak lag desired − actual (cm) | "
           "distance to the policy's own chunks (cm; its own samples: " + f"{med('new', 'own_nn_cm'):.2f}" + ") | noise size z²/n |", "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    P = {}
    for k, lab in ARMS:
        ms = [m for b in bs for m in arm(b, k)]
        r = dict(main=main_metric(ms), per_seed=[main_metric(arm(b, k)) for b in bs], early=main_metric(ms, lambda m: m["timing"] == "early"),
                 late=main_metric(ms, lambda m: m["timing"] == "late"), obey=float(np.mean([m["obey"] for m in ms])),
                 collided=float(np.mean([m["collided"] for m in ms])), speed=med(k, "speed"), lag=med(k, "lag"), nn=med(k, "nn_cm"), typ=med(k, "typ"),
                 cells={f"{L}|{t}": main_metric(ms, lambda m, L=L, t=t: m["L"] == L and m["timing"] == t) for t in ("early", "late") for L in range(3)})
        P[k] = r
        f = lambda v, d=2: "–" if v is None or np.isnan(v) else f"{v:.{d}f}"
        md.append(f"| {lab} | **{r['main']:.2f}** | {' / '.join(f'{x:.2f}' for x in r['per_seed'])} | {r['early']:.2f} | {r['late']:.2f} | {r['obey']:.2f} | "
                  f"{r['collided']:.2f} | {f(r['speed'], 1)} | {f(r['lag'], 1)} | {f(r['nn'])} | {f(r['typ'])} |")
    md += ["", "Main metric per row and timing:", "", "| arm | " + " | ".join(f"{ROWS[L]}, {t}" for t in ("early", "late") for L in range(3)) + " |", "|---|" + "---:|" * 6]
    md += [f"| {lab} | " + " | ".join(f"{P[k]['cells'][c]:.2f}" for c in P[k]["cells"]) + " |" for k, lab in ARMS if k in ("new", "noise", "best8", "best_resid", "jump", "ramp", "ctrl")]
    md += ["", "Tuned on calibration streams (strength, variant: one chunk = `first`, until the row is passed = `pass`):", "",
           "| seed | timing | noise push | noise, any size | jump | ramp | controller | matched | best of 8 | best residual |", "|---|---|---|---|---|---|---|---|---|---|"]
    md += [f"| {seed(b)} | {t} | " + " | ".join(setting(b, t, k) for k in ("noise", "noise_any", "jump", "ramp", "ctrl", "matched", "best8")) + f" | {b['tuned'][t]['best_resid']} |"
           for b in bs for t in ("early", "late")]
    sels = (("all", lambda m: True), ("early", lambda m: m["timing"] == "early"), ("late", lambda m: m["timing"] == "late"))
    pairs = (("noise", "best_resid"), ("noise_any", "best_resid"), ("best8", "noise"), ("best8", "best_resid"), ("noise", "matched"), ("noise", "random"), ("noise", "new"))
    Q = {f"{x} - {y}": {n: compare(bs, x, y, s) for n, s in sels} for x, y in pairs}
    md += ["", "Paired differences of the main metric in points (95 % interval over seed × stream units; per seed in brackets):", "",
           "| comparison | all | early | late |", "|---|---|---|---|"]
    fmt = lambda c: f"{100 * c['diff']:+.0f} ({100 * c['ci'][0]:+.0f} to {100 * c['ci'][1]:+.0f}) [{' / '.join(f'{100 * p:+.0f}' for p in c['per_seed'])}]"
    md += [f"| {k} | " + " | ".join(fmt(v[n]) for n, _ in sels) + " |" for k, v in Q.items()]
    v = verdict(Q["noise - best_resid"]["all"])
    extra = []
    if Q["best8 - noise"]["all"]["diff"] >= .1:
        extra.append("selecting among samples beats pushing the noise")
    md += ["", f"**By the rule of section 5: {'; '.join([v] + extra)}.**"]
    S[title] = dict(arms=P, differences=Q, verdict=v, extra=extra,
                    tuned={seed(b): b["tuned"] for b in bs}, base={seed(b): b["test_base"] for b in bs},
                    sanity={seed(b): dict(zero=b["zero_command_diff_mm"], agreement=b["direction_agreement"]) for b in bs})
    return P


def draw_scene(a, demo=None):
    import matplotlib.pyplot as plt
    for x, y, r in OBST:
        a.add_patch(plt.Circle((y, x), r, color="#d63031", zorder=3))
    a.axvline(0.35, color="#2ca25f", lw=2, alpha=.6)
    a.set(xlim=(-0.32, 0.40), ylim=(0.86, 0.14), aspect="equal", xticks=[], yticks=[])
    for q in a.spines.values():
        q.set_color("#cccccc")


def figures(out, root, rows, ch, A, B, P):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "axes.titlesize": 10})
    # ---- routes of the policy alone, and the gates over training
    sufs = [s for s, _ in STEPS if Path(root, "part_a", f"flow_s0{s}.npz").exists()]
    fig = plt.figure(figsize=(3.1 * (len(sufs) + 1), 7.2))
    gs = fig.add_gridspec(2, len(sufs) + 1, height_ratios=[1.25, 1])
    a = fig.add_subplot(gs[0, 0])
    draw_scene(a)
    for d in load_demos():
        a.plot(d["cur"][:, 1], d["cur"][:, 0], color="#257de0" if d["cur"][np.argmax(d["cur"][:, 1] >= LEVEL_Y[0]), 0] < 0.5 else "#f47230", lw=.7, alpha=.6)
    a.set_title("96 human demonstrations")
    for j, s in enumerate(sufs):
        a, z = fig.add_subplot(gs[0, j + 1]), np.load(Path(root, "part_a", f"flow_s0{s}.npz"))
        draw_scene(a)
        for p, ok in zip(z["paths"], z["success"]):
            p = p[~np.isnan(p[:, 0])]
            side = p[np.argmax(p[:, 1] >= LEVEL_Y[0]), 0] < 0.5
            a.plot(p[:, 1], p[:, 0], color="#257de0" if side else "#f47230", lw=.7, alpha=.6 if ok else .9, ls="-" if ok else ":")
            if not ok:
                a.plot(p[-1, 1], p[-1, 0], "x", color="black", ms=4, zorder=5)
        r = A[f"flow_s0{s}"]["alone"]
        a.set_title(f"policy, {dict(STEPS)[s]:,} steps" + ("  ← part B" if s == ch["suffix"] else "") + f"\nsuccess {r['success']:.2f}, {r['routes']} routes")
    h = max(1, (len(sufs) + 1) // 2)
    a = fig.add_subplot(gs[1, :h])
    x = [r["steps"] for r in rows]
    a.plot(x, [r["success"] for r in rows], "o-", color="#00a383", lw=2, label="success of the policy alone")
    a.plot(x, [r["entropy"] for r in rows], "s--", color="#555", lw=1.5, label="route entropy (1 = all 24 routes equally)")
    a.axhline(G1, color="#00a383", lw=1, ls=":")
    a.set(xscale="log", ylim=(0, 1.05), xlabel="training steps", xticks=x, xticklabels=[f"{v // 1000}k" for v in x])
    a.set_title("(b) Task success and variety of routes")
    a.legend(frameon=False, fontsize=8)
    a.grid(color="#ececec")
    a = fig.add_subplot(gs[1, h:])
    for L, c in enumerate(("#f47230", "#7a5af8", "#257de0")):
        a.plot(x, [r["switch_early"][L] for r in rows], "o-", color=c, lw=2, label=f"{ROWS[L]}, early")
        a.plot(x, [r["switch_late"][L] for r in rows], "o:", color=c, lw=1.5, label=f"{ROWS[L]}, late")
    a.axhline(G2, color="#333", lw=1, ls=":")
    a.set(xscale="log", ylim=(0, 1.0), xlabel="training steps", xticks=x, xticklabels=[f"{v // 1000}k" for v in x])
    a.set_title("(c) Second way at a state: share of fresh noises that take another gap")
    a.legend(frameon=False, fontsize=8, ncol=3)
    a.grid(color="#ececec")
    fig.suptitle("(a) Paths of the hand, start at the left, goal line at the right (blue / orange: side at row 1; x: collision). seed 0, 100 noises", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig_modes.png", dpi=130)
    plt.close(fig)
    # ---- steering
    keys = ("new", "noise", "noise_any", "best8", "random", "matched", "jump", "ramp", "ctrl", "best_resid")
    fig, ax = plt.subplots(3, len(P), figsize=(9.5 * len(P), 12.5), squeeze=False)
    for j, (title, p) in enumerate(P.items()):
        bs = B[title]
        a, wd = ax[0, j], 0.085
        for g, t in enumerate(("main", "early", "late")):
            for i, k in enumerate(keys):
                xx = g + (i - len(keys) / 2 + .5) * wd
                a.bar(xx, p[k][t], wd * .9, color=COL[k], label=dict(ARMS)[k].replace("*", "") if g == 0 else None)
                a.text(xx, p[k][t] + .015, f"{p[k][t]:.2f}", ha="center", fontsize=6.5, rotation=90)
                per = [main_metric(arm(b, k), (lambda m: True) if t == "main" else (lambda m, t=t: m["timing"] == t)) for b in bs]
                a.plot([xx] * len(per), per, ".", color="black", ms=3)
        a.set_xticks(range(3), ["all commands", "early\n(10-18 cm before the row)", "late\n(≤ 10 cm before the row)"])
        a.set(ylim=(0, 1.15), ylabel="commanded gap taken and goal reached")
        a.set_title(f"{title}\n(a) Told to take the neighbouring gap (dots: training seeds)")
        a.grid(axis="y", color="#ececec")
        a = ax[1, j]
        for i, k in enumerate(keys):
            a.bar(i - .2, p[k]["collided"], .4, color=COL[k])
            a.bar(i + .2, p[k]["obey"], .4, color=COL[k], alpha=.45)
            a.text(i - .2, p[k]["collided"] + .01, f"{p[k]['collided']:.2f}", ha="center", fontsize=7)
            a.text(i + .2, p[k]["obey"] + .01, f"{p[k]['obey']:.2f}", ha="center", fontsize=7)
        a.set_xticks(range(len(keys)), [dict(ARMS)[k].replace("*", "").replace(", ", ",\n").replace(" (", "\n(").replace("best residual", "best\nresidual").replace("matched residual", "matched\nresidual").replace("random push", "random\npush").replace("noise push", "noise\npush").replace("policy alone", "policy\nalone") for k in keys], fontsize=7.5)
        a.set(ylim=(0, 1.1))
        a.set_title("(b) Collisions (solid) and commanded gap taken, whatever happens later (pale)")
        a.grid(axis="y", color="#ececec")
        a = ax[2, j]
        for i, k in enumerate(keys):
            a.bar(i - .2, p[k]["speed"], .4, color=COL[k])
            a.bar(i + .2, p[k]["nn"], .4, color=COL[k], alpha=.45)
            a.text(i - .2, p[k]["speed"] * 1.05, f"{p[k]['speed']:.1f}", ha="center", fontsize=7)
            a.text(i + .2, p[k]["nn"] * 1.05, f"{p[k]['nn']:.1f}", ha="center", fontsize=7)
        a.axhline(1.25 * np.sqrt(2), color="#333", lw=1, ls=":")
        a.set_xticks(range(len(keys)), [dict(ARMS)[k].replace("*", "").replace(", ", ",\n").replace(" (", "\n(").replace("best residual", "best\nresidual").replace("matched residual", "matched\nresidual").replace("random push", "random\npush").replace("noise push", "noise\npush").replace("policy alone", "policy\nalone") for k in keys], fontsize=7.5)
        a.set(yscale="log", ylabel="cm")
        a.set_title("(c) Is the motion still natural? Peak hand speed per step (solid; dotted: fastest demonstration step)\n"
                    "and distance of the executed chunk from the policy's own chunks (pale)")
        a.grid(axis="y", color="#ececec")
    fig.legend(*ax[0, 0].get_legend_handles_labels(), frameon=False, fontsize=9, ncol=5, loc="lower center")
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(out / "fig_steer.png", dpi=110)
    plt.close(fig)
    # ---- example paths: first 12 streams of each cell, chosen step, seed 0
    title = next(iter(P))
    b = B[title][0]
    z = np.load(Path(root, "part_b", f"{b['name']}.npz"))
    cols = (("base", "policy alone", "alone"), ("noise_path", "noise push (≤ 2 sigma)", "noise"), ("best8_path", "best of 8", "best8"), (None, "best residual", "best_resid"))
    fig, ax = plt.subplots(6, 4, figsize=(13, 17.5))
    n = len(b["arms"]["new"]) // 6
    for c, (L, t) in enumerate((L, t) for t in ("early", "late") for L in range(3)):
        for q, (key, lab, k) in enumerate(cols):
            a = ax[c, q]
            draw_scene(a)
            key = key or f"{b['tuned'][t]['best_resid']}_path"
            ms = arm(b, k)[c * n:(c + 1) * n]
            for i in range(min(12, n)):
                p, m = z[key][c * n + i], ms[i]
                p = p[~np.isnan(p[:, 0])]
                tr = int(z["noise_trig"][c * n + i])
                good = m["obey"] and m["success"]
                a.plot(p[:tr + 1, 1], p[:tr + 1, 0], color="#bbbbbb", lw=.8)
                a.plot(p[tr:, 1], p[tr:, 0], color=COL["alone" if k == "alone" else k] if (good or k == "alone") else "#222222", lw=1.1, alpha=.85, ls="-" if (good or k == "alone") else ":")
                if m["collided"]:
                    a.plot(p[-1, 1], p[-1, 0], "x", color="black", ms=5, zorder=5)
            a.set_title(f"{lab}: {main_metric(ms):.2f}" if k != "alone" else lab, fontsize=9)
            if q == 0:
                a.set_ylabel(f"{ROWS[L]}, {t}", fontsize=10)
    fig.suptitle(f"{title}, seed {seed(b)}: 12 episodes per panel. Grey: before the command. Coloured: commanded gap taken and goal reached. "
                 "Black dotted: not.\nx: collision. Number: main metric over all episodes of the cell. The best residual is the one chosen on calibration.", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(out / "fig_paths.png", dpi=110)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="runs/multimodal_policies/avoiding")
    p.add_argument("--out", default="runs/multimodal_policies/avoiding/report")
    a = p.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise SystemExit(f"{out}/summary.json exists; use a new --out")
    A = {f.stem: json.load(open(f)) for f in sorted((root / "part_a").glob("*.json"))}
    Bj = {f.stem: json.load(open(f)) for f in sorted((root / "part_b").glob("*.json"))}
    info, rows = json.load(open(root / "data/info.json")), table(root)
    ch = choose(rows)
    S = dict(part_a=rows, chosen=ch)
    md = ["# avoiding: noise steering against an action residual when crossing between routes is punished (D3IL Avoiding)", "",
          f"{info['demos']} human demonstrations ({info['routes']} routes; replayed in the simulator: success {info['replay_success']:.2f}); state input; "
          "flow policy of 19 M parameters; chunk 16, 5 executed. Values are means over 3 training seeds.", "",
          "## Part A: does the policy work, and does it keep a second way at a state?", "",
          "Second way = share of fresh noises, drawn at the decision point, that pass the row through another gap than the same episode did before.", "",
          "| training steps | policies | success alone | collisions | routes among 100 episodes (of 24) | route entropy | second way, early: row 1 / 2 / 3 | second way, late: row 1 / 2 / 3 | "
          "sd of the 5-step x move over noises, early (cm): row 1 / 2 / 3 | noise share of that move |", "|---:|---:|---:|---:|---:|---:|---|---|---|---|"]
    t3 = lambda v: " / ".join(f"{x:.2f}" for x in v)
    md += [f"| {r['steps']:,} | {r['policies']} | {r['success']:.2f} | {r['collided']:.2f} | {r['routes']:.1f} | {r['entropy']:.2f} | {t3(r['switch_early'])} | "
           f"{t3(r['switch_late'])} | {t3(r['sd_cm'])} | {t3(r['share'])} |" for r in rows]
    md += ["", f"- G1 (success ≥ {G1}) and G2 (second way at the early decision points ≥ {G2}): part B runs on **{ch['steps']:,} steps** "
           f"(latest step that passes; G2 applied to {ch['rule']})." if ch["steps"] else "- No step passes G1 and G2."]
    P, Bs = {}, {}
    for suf in dict.fromkeys([ch["suffix"], ""]):
        bs = sorted([b for k, b in Bj.items() if re.fullmatch(rf"flow_s\d+{suf}", k)], key=seed) if suf is not None else []
        if bs:
            title = f"{dict(STEPS)[suf]:,} training steps" + (" (the step chosen by the gates)" if suf == ch["suffix"] else " (final policies)")
            P[title], Bs[title] = part_b(md, S, bs, title), bs
    md += ["", "## Sanity", "", "- same noise twice, policy output: max difference " + ", ".join(f"{v['det']:.2g}" for v in A.values()),
           "- base episode run twice (the simulator's reset keeps ~1 mm of history): same route in "
           + ", ".join(f"{b['test_base']['same_route']:.2f}" for b in Bj.values()) + " of the streams; only streams with the same route and success both times are used",
           "- a command of strength 0 against the base episode, max path difference (mm): " + ", ".join(f"{b['zero_command_diff_mm']:.2f}" for b in Bj.values()),
           "- agreement of the noise direction between states (median cosine): " + ", ".join(f"{b['direction_agreement']:.2f}" for b in Bj.values()),
           "", "![](fig_modes.png)", "", "![](fig_steer.png)", "", "![](fig_paths.png)"]
    if P:
        figures(out, root, rows, ch, A, Bs, P)
    (out / "summary.json").write_text(json.dumps(S, indent=1, default=float))
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
