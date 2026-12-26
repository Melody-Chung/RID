"""unreliable_commander analysis. python -m experiments.multimodal_policies.unreliable_commander.analyze --root runs/multimodal_policies/unreliable_commander --out runs/multimodal_policies/unreliable_commander/report [--names flow_s0_k2]"""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.multimodal_policies.unreliable_commander.vlm import LEVELS
from experiments.multimodal_policies.unreliable_commander.card import ALPHA, DX, OOD

LAB = dict(plain="policy alone (new noise)", astra_noise="**Astra → noise**", astra_resid="**Astra → residual**", push="fixed noise push (noise_skills)", res_hold="fixed residual, held (noise_skills)",
           res_once="fixed residual, first 5 steps (noise_skills)", rule_resid="rule: straight to the given gap, held residual", ctrl="feedback controller to the given gap")
COL = dict(plain="#8a8a8a", astra_noise="#f47230", astra_resid="#257de0", push="#f7b68f", res_hold="#bcd8f7", res_once="#7db4f0", rule_resid="#7a5af8", ctrl="#0b3c86")
LN = dict(exact="exact", side="side only", shift4="shifted 4 cm", shift8="shifted 8 cm")
DEG = ("side", "shift4", "shift8")
per = lambda v: f"{np.mean(v):.2f}" + (f" ({' / '.join(f'{x:.2f}' for x in v)})" if len(v) > 1 else "")


def pick(d, arm, lv):
    """Rows of one arm at one level; arms without levels are the same at every level."""
    r = [m for m in d["rows"] if m["arm"] == arm and m["level"] in (lv, "-")]
    return {(m["L"], m["stream"]): m for m in r}


def val(D, arm, lv, key, sel=lambda m: True):
    out = []
    for d in D:
        v = [m[key] for m in pick(d, arm, lv).values() if sel(m)]
        out.append(float(np.mean(v)) if v else np.nan)
    return out


def diff(D, x, y, key, levels, sel=lambda m: True):
    """Paired difference in points; bootstrap over (training, stream), all rows and levels of a stream together."""
    U, seeds = [], []
    for d in D:
        g = {}
        for lv in levels:
            a, b = pick(d, x, lv), pick(d, y, lv)
            for k in a:
                if k in b and sel(a[k]):
                    g.setdefault(k[1], []).append(float(a[k][key]) - float(b[k][key]))
        U += list(g.values())
        seeds.append(100 * float(np.mean([v for q in g.values() for v in q])))
    s, n = np.array([sum(u) for u in U]), np.array([len(u) for u in U])
    i = np.random.default_rng(0).integers(0, len(U), (4000, len(U)))
    b = 100 * s[i].sum(1) / n[i].sum(1)
    return dict(mean=float(100 * s.sum() / n.sum()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), seeds=seeds)


fd = lambda d: f"{d['mean']:+.0f} ({d['lo']:+.0f} to {d['hi']:+.0f}) [{' / '.join(f'{v:+.0f}' for v in d['seeds'])}]"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="runs/multimodal_policies/unreliable_commander")
    p.add_argument("--out", default="runs/multimodal_policies/unreliable_commander/report")
    p.add_argument("--names", nargs="*")
    a = p.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise SystemExit(f"{out}/summary.json exists; use a new --out")
    names = a.names or sorted(f.stem for f in (root / "data").glob("*.json"))
    D, K = [json.load(open(root / "data" / f"{n}.json")) for n in names], [json.load(open(root / "card" / f"{n}.json")) for n in names]
    n = len(pick(D[0], "plain", "exact"))
    ARM = [("plain", LEVELS), ("astra_noise", LEVELS), ("astra_resid", LEVELS), ("rule_resid", ("exact", "shift4", "shift8")), ("ctrl", ("exact", "shift4", "shift8")), ("push", LEVELS), ("res_once", LEVELS), ("res_hold", LEVELS)]
    S = dict(policies=names, episodes=n, arms={}, diff={}, tests={})
    md = ["# unreliable_commander: an unreliable commander (Astra) steering the noise or a residual (D3IL Avoiding)", "",
          f"Policies: {', '.join(names)} (2,000 training steps). {n} paired episodes per arm, level and policy. One command right after a row is passed (row 1: at the start): take the neighbouring gap of the next row and reach the goal. "
          "Astra (gpt-6-astra, effort low) is asked once and sets a value and a duration. All arms of an episode share the same noise. Arms without levels use the side only, so their number is the same at every level. "
          "In brackets: each training.", ""]
    for key, title in (("success", "Task completed (goal line without a collision, through any gap)"), ("good", "Command followed (task completed through the commanded gap)"), ("collided", "Collisions")):
        md += [f"## {title}", "", "| arm | " + " | ".join(LN[lv] for lv in LEVELS) + " | degraded, pooled |", "|---|" + "---:|" * 5]
        for arm, lvs in ARM:
            v = {lv: val(D, arm, lv, key) for lv in lvs}
            dg = np.mean([v[lv] for lv in DEG if lv in v], 0)
            S["arms"].setdefault(arm, {})[key] = dict(v, degraded=list(map(float, dg)))
            md.append(f"| {LAB[arm]} | " + " | ".join(per(v[lv]) if lv in v else "–" for lv in LEVELS) + f" | {per(dg)} |")
        md.append("")
    md += ["## Paired differences, points (95 % interval over training × stream) [each training]", "", "| comparison | level | task completed | command followed | collisions |", "|---|---|---|---|---|"]
    for x, y, lvs in (("astra_noise", "astra_resid", LEVELS), ("astra_noise", "plain", LEVELS), ("astra_resid", "plain", LEVELS), ("astra_noise", "push", LEVELS), ("push", "res_once", ("exact",)), ("push", "rule_resid", ("exact", "shift4", "shift8")),
                      ("push", "ctrl", ("exact", "shift4", "shift8")), ("astra_noise", "ctrl", ("exact", "shift4", "shift8"))):
        for lab, q in [(LN[lv], (lv,)) for lv in lvs] + ([("**degraded, pooled**", tuple(lv for lv in lvs if lv != "exact"))] if len(lvs) > 1 else []):
            r = {key: diff(D, x, y, key, q) for key in ("success", "good", "collided")}
            S["diff"][f"{x} - {y} | {lab.strip('*')}"] = r
            md.append(f"| {x} − {y} | {lab} | " + " | ".join(fd(r[key]) for key in ("success", "good", "collided")) + " |")
    g = lambda x, y, lab, key: S["diff"][f"{x} - {y} | {lab}"][key]
    safe, fol = g("astra_noise", "astra_resid", "degraded, pooled", "success"), g("astra_noise", "astra_resid", "degraded, pooled", "good")
    harm = {lv: g("astra_noise", "plain", LN[lv], "success") for lv in LEVELS}
    ex = g("astra_noise", "astra_resid", "exact", "good")
    t = dict(H_safe=safe["mean"] >= 10 and safe["lo"] > 0 and all(v > 0 for v in safe["seeds"]), H_harmless=all(h["mean"] >= -5 and h["lo"] > -10 for h in harm.values()), H_cross=ex["mean"] <= 0 and fol["mean"] >= -10)
    if not t["H_safe"]:
        v = "the claim is not supported on this task (H-safe fails)"
    elif not t["H_harmless"]:
        v = "safer than the residual, but not harmless"
    else:
        v = "the noise is the better channel for an unreliable commander" if fol["mean"] >= -10 else "a trade-off: safer, but obeys less"
    S["tests"] = dict({k: bool(x) for k, x in t.items()}, verdict=v)
    hc = [r for d in D for r in d["h_card"]]
    b = [r for r in hc if r["alpha"] >= 2]
    hr, he = float(np.mean([r["right"] for r in b])), float(np.median([r["err"] for r in hc]))
    S["tests"].update(H_card=bool(hr >= .9 and he <= .5), card_right=hr, card_err_cm=he)
    md += ["", "## Decision rule (ROADMAP, section 8)", "", "| test | value | passes |", "|---|---|---|",
           f"| H-safe: noise − residual, task completed, degraded (≥ +10, interval > 0, same sign in every training) | {fd(safe)} | **{'yes' if t['H_safe'] else 'no'}** |",
           "| H-harmless: noise − policy alone, task completed, every level (≥ −5, interval > −10) | " + "; ".join(f"{LN[lv]} {fd(h)}" for lv, h in harm.items()) + f" | **{'yes' if t['H_harmless'] else 'no'}** |",
           f"| H-cross: command followed, residual ≥ noise at exact, noise − residual ≥ −10 degraded | exact {fd(ex)}; degraded {fd(fol)} | **{'yes' if t['H_cross'] else 'no'}** |",
           f"| H-card: right direction at 2.25 and 3 sigma ≥ 0.90; median error of the 5-step displacement ≤ 0.5 cm (new states) | {hr:.2f}; {he:.2f} cm | **{'yes' if S['tests']['H_card'] else 'no'}** |",
           "", f"**Outcome by the rule: {v}.**", ""]
    # ---- rows, target on an obstacle, Astra's choices
    md += ["## By row (exact / degraded pooled)", "", "| arm | " + " | ".join(f"row {L + 1}: {q}" for q in ("completed", "followed") for L in range(3)) + " |", "|---|" + "---:|" * 6]
    for arm, lvs in ARM:
        cell = lambda key, L: f"{np.mean(val(D, arm, 'exact', key, lambda m: m['L'] == L)):.2f} / {np.mean([val(D, arm, lv, key, lambda m: m['L'] == L) for lv in DEG if lv in lvs]):.2f}"
        S["arms"][arm]["rows"] = {key: [cell(key, L) for L in range(3)] for key in ("success", "good")}
        md.append(f"| {LAB[arm]} | " + " | ".join(cell(key, L) for key in ("success", "good") for L in range(3)) + " |")
    md += ["", "## Shifted 8 cm: does the shifted target lie on an obstacle?", "", "| arm | on an obstacle: n | completed | followed | collided | in free space: n | completed | followed | collided |", "|---|" + "---:|" * 8]
    S["on_obstacle"] = {}
    for arm in ("plain", "astra_noise", "astra_resid", "rule_resid", "ctrl"):
        c = []
        for want in (True, False):
            M = [pick(d, arm, "shift8")[k] for d in D for k, m in pick(d, "astra_noise", "shift8").items() if m["on_obstacle"] == want]
            c += [f"{len(M)}"] + [f"{np.mean([m[key] for m in M]):.2f}" for key in ("success", "good", "collided")]
        S["on_obstacle"][arm] = c
        md.append(f"| {LAB[arm]} | " + " | ".join(c) + " |")
    md += ["", "## What Astra chose", "", "| channel | level | size of the value (median, middle half) | at the limit | no correction | until the row is passed | against the commanded side | displacement after 5 steps toward the command, cm | distance from the policy's own chunks, cm | z²/n |", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    S["choice"] = {}
    for arm, lim in (("astra_noise", 3.0), ("astra_resid", 2.5)):
        for lv in LEVELS:
            M = [m for d in D for m in pick(d, arm, lv).values()]
            v = np.array([m["v"] for m in M])
            q = np.percentile(np.abs(v), [25, 50, 75])
            s = dict(median=float(q[1]), limit=float((np.abs(v) >= lim).mean()), zero=float((v == 0).mean()), hold=float(np.mean([m["dur"] == "hold" and m["v"] != 0 for m in M])), against=float(np.mean([np.sign(m["v"]) == -m["S"] for m in M])),
                     d5=float(np.median([m["dx5"] * m["S"] for m in M])), nn=float(np.median([m["nn_cm"] for m in M])), typ=float(np.median([m["typ"] for m in M])))
            S["choice"][f"{arm}|{lv}"] = s
            md.append(f"| {LAB[arm]} | {LN[lv]} | {q[1]:.2f} ({q[0]:.2f} to {q[2]:.2f}) | {s['limit']:.2f} | {s['zero']:.2f} | {s['hold']:.2f} | {s['against']:.2f} | {s['d5']:+.2f} | {s['nn']:.2f} | {s['typ']:.2f} |")
    nn = {arm: float(np.median([m["nn_cm"] for d in D for m in pick(d, arm, "exact").values()])) for arm, _ in ARM}
    S["nn_cm"] = nn
    md += ["", "Distance of the first steered chunk from the policy's own chunks, cm (median, exact level): " + ", ".join(f"{LAB[k].strip('*')} {v:.2f}" for k, v in nn.items()) + ".", "",
           "## The map cards (mean over trainings; medians of the shifts, cm)", "", "| value | acts for | " + " | ".join(f"row {L + 1}: 5 steps / at the row / commanded gap / collided" for L in range(3)) + " |", "|---|---|" + "---|" * 3]
    for ch, V in (("alpha", (*ALPHA, OOD)), ("dx", DX)):
        for v in V:
            for dur in ("once", "hold"):
                if f"0|1|{ch}|{v:g}|{dur}" not in K[0]["table"]:
                    continue
                c = []
                for L in range(3):
                    T = [(k["table"][f"{L}|{s}|{ch}|{v:g}|{dur}"], s) for k in K for s in (-1, 1)]
                    c.append(f"{np.mean([r['d5'][1] * s for r, s in T]):+.1f} / {np.nanmean([r['drow'][1] * s for r, s in T]):+.1f} / {np.mean([r['gap'] for r, _ in T]):.2f} / {np.mean([r['collided'] for r, _ in T]):.2f}")
                md.append(f"| {'alpha ' if ch == 'alpha' else 'Δx '}{v:g} | {'5 steps' if dur == 'once' else 'until the row'} | " + " | ".join(c) + " |")
    md += ["", "Signs: positive = toward the commanded side. alpha 6 was not on Astra's card.", "", "## Sanity", "",
           f"- reference episodes replayed: largest path difference {', '.join('%.1f' % d['repeat_diff_mm'] for d in D)} mm; noise_skills's ordinary-noise arm gives the same gap and outcome in {', '.join('%.2f' % d['fresh_agrees_b5'] for d in D)}",
           f"- Astra: {sum(d['calls'] for d in D):,} calls, {sum(d['retries'] for d in D)} repeated, {sum(d['clipped'] for d in D)} values clipped, {np.median([d['call_seconds'] for d in D]):.1f} s per call (median), {sum(d['tokens'] for d in D) / 1e6:.1f} million tokens",
           "", "![](fig_levels.png)", "", "![](fig_card.png)", "", "![](fig_paths.png)"]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    json.dump(S, open(out / "summary.json", "w"), indent=1)
    figures(out, D, K, S, root, names)
    print("\n".join(md))


def figures(out, D, K, S, root, names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from experiments.multimodal_policies.avoiding.sim import LEVEL_Y, OBST
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "axes.titlesize": 11})
    x, strip = np.arange(4), lambda s: s.replace("**", "")
    fig, ax = plt.subplots(1, 3, figsize=(16.5, 5.6))
    for a, (key, title) in zip(ax, (("success", "task completed (any gap, no collision)"), ("good", "command followed and goal reached"), ("collided", "collisions"))):
        for arm, ls, lw, ms in (("plain", ":", 1.8, 0), ("rule_resid", "--", 1.4, 4), ("ctrl", "--", 1.4, 4), ("astra_resid", "-", 2.6, 7), ("astra_noise", "-", 2.6, 7)):
            y = np.array([[S["arms"][arm][key][lv][i] if lv in S["arms"][arm][key] else np.nan for lv in LEVELS] for i in range(len(D))])
            m = y.mean(0)
            ok = np.isfinite(m)
            a.plot(x[ok], m[ok], ls, marker="o" if ms else None, ms=ms, lw=lw, color=COL[arm], label=strip(LAB[arm]), zorder=3 if lw > 2 else 2)
            if len(y) > 1 and lw > 2:
                a.fill_between(x[ok], (m - y.std(0, ddof=1))[ok], (m + y.std(0, ddof=1))[ok], color=COL[arm], alpha=.16, lw=0)
        a.set_xticks(x, [LN[lv].replace(" ", "\n", 1) for lv in LEVELS])
        a.set(ylim=(0, 1.02), xlabel="what the commander knows")
        a.set_title(title)
        a.grid(axis="y", color="#ececec")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=9.5)
    fig.suptitle(f"Mean ± sample SD over {len(D)} training(s), {S['episodes']} paired episodes each", x=.01, ha="left", fontsize=10.5)
    fig.tight_layout(rect=(0, .06, 1, .97))
    fig.savefig(out / "fig_levels.png", dpi=115)
    plt.close(fig)
    # ---- cards: displacement after 5 steps, commanded gap and collisions against the value
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.4))
    RC = ["#257de0", "#f47230", "#00a383"]
    for i, (ch, V, xl) in enumerate((("alpha", (*ALPHA, OOD), "alpha (sigma); 6 is out of the allowed range"), ("dx", DX, "residual (cm per step)"))):
        for j, (f, t) in enumerate((("d5", "sideways shift after 5 steps (cm)"), ("gap", "share through the commanded gap (held)"), ("collided", "collisions (held)"))):
            for L in range(3):
                y = []
                for v in V:
                    q = [(k["table"][f"{L}|{s}|{ch}|{v:g}|hold"], s) for k in K for s in (-1, 1)]
                    y.append(np.mean([r["d5"][1] * s for r, s in q]) if f == "d5" else np.mean([r[f] for r, _ in q]))
                if f != "d5":
                    y = [np.mean([k["table"][f"{L}|{s}|0"][f] for k in K for s in (-1, 1)])] + y
                ax[i, j].plot(V if f == "d5" else (0, *V), y, "o-", color=RC[L], label=f"before row {L + 1}")
            ax[i, j].set(xlabel=xl, ylim=(None, None) if f == "d5" else (0, 1.02))
            ax[i, j].set_title(("noise: " if i == 0 else "residual: ") + t)
            ax[i, j].grid(color="#ececec")
    ax[0, 0].legend(frameon=False)
    fig.suptitle(f"Map cards, mean over {len(K)} training(s), positive = toward the commanded side", x=.01, ha="left", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, .97))
    fig.savefig(out / "fig_card.png", dpi=110)
    plt.close(fig)
    # ---- paths of the first training: commands per row at exact and shift8, both channels
    z = np.load(root / "data" / f"{names[0]}.npz")
    cols = [("plain", "-"), ("astra_noise", "exact"), ("astra_resid", "exact"), ("astra_noise", "shift8"), ("astra_resid", "shift8")]
    fig, ax = plt.subplots(3, 5, figsize=(17, 9.2))
    for j, (arm, lv) in enumerate(cols):
        M, P = [m for m in D[0]["rows"] if (m["arm"], m["level"]) == (arm, lv)], z[f"{arm}|{lv}"]
        for L in range(3):
            a = ax[L, j]
            I = [i for i, m in enumerate(M) if m["L"] == L][:15]
            for X, Y, r in OBST:
                a.add_patch(plt.Circle((Y, X), r, color="#d63031"))
            for i in I:
                m, p, t = M[i], P[i], int(z["t0"][i])
                a.plot(p[: t + 1, 1], p[: t + 1, 0], color="#cccccc", lw=.8)
                a.plot(p[t:, 1], p[t:, 0], color=COL[arm], lw=1.1, ls="-" if m["success"] else ":")
                if m["collided"]:
                    q = p[np.isfinite(p[:, 0])][-1]
                    a.plot(q[1], q[0], "kx", ms=7, mew=2, zorder=5)
            a.axvline(LEVEL_Y[L], color="#2ca25f", lw=.8, ls=":")
            a.set(xlim=(-.33, .41), ylim=(.84, .16), aspect="equal", xticks=[], yticks=[])
            v = [m for m in M if m["L"] == L]
            a.set_title(f"completed {np.mean([m['success'] for m in v]):.2f}, followed {np.mean([m['good'] for m in v]):.2f}", fontsize=9)
            if L == 0:
                a.text(0, 1.13, strip(LAB[arm]) + ("" if lv == "-" else f", {LN[lv]}"), transform=a.transAxes, fontsize=10.5, weight="bold")
            if j == 0:
                a.set_ylabel(f"command for row {L + 1}")
    fig.suptitle(f"Training {names[0]}, first 15 test episodes per row. Grey: before the command; dotted: goal not reached; x: collision", x=.01, ha="left", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, .95), h_pad=1.5)
    fig.savefig(out / "fig_paths.png", dpi=105)
    plt.close(fig)


if __name__ == "__main__":
    main()
