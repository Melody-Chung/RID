"""unreliable_commander (shift-only card) analysis (ROADMAP, section 12). python -m experiments.multimodal_policies.unreliable_commander.analyze_shift --root runs/multimodal_policies/unreliable_commander --out runs/multimodal_policies/unreliable_commander/report_shift [--names flow_s0_k2]"""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.multimodal_policies.unreliable_commander.analyze import COL, LAB, diff, fd, per, pick, val

LV = ("exact", "shift8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="runs/multimodal_policies/unreliable_commander")
    p.add_argument("--out", default="runs/multimodal_policies/unreliable_commander/report_shift")
    p.add_argument("--names", nargs="*")
    a = p.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise SystemExit(f"{out}/summary.json exists; use a new --out")
    names = a.names or sorted(f.stem for f in (root / "data_shift").glob("*.json"))
    D, F = ([json.load(open(root / d / f"{n}.json")) for n in names] for d in ("data_shift", "data"))
    S = dict(policies=names, arms={}, diff={}, tests={})
    md = ["# unreliable_commander (shift-only card): Astra gets only the displacement of each setting (D3IL Avoiding)", "",
          f"Policies: {', '.join(names)}. {len(pick(D[0], 'plain', 'exact'))} paired episodes per arm, level and policy. As unreliable_commander, but the map card has no columns on the gap taken, collisions or the goal line. "
          "\"Full card\" = the first part, same episodes. In brackets: each training.", "",
          "| arm | " + " | ".join(f"{t}, {lv}" for t in ("completed", "followed", "collided") for lv in ("exact", "shifted 8 cm")) + " |", "|---|" + "---:|" * 6]
    for lab, X, arm in [(LAB["plain"], D, "plain"), (LAB["astra_noise"], D, "astra_noise"), (LAB["astra_resid"], D, "astra_resid"), ("Astra → noise, full card", F, "astra_noise"), ("Astra → residual, full card", F, "astra_resid"),
                        (LAB["ctrl"], F, "ctrl"), (LAB["rule_resid"], F, "rule_resid"), (LAB["push"], F, "push"), (LAB["res_once"], F, "res_once")]:
        v = {k: {lv: val(X, arm, lv, k) for lv in LV} for k in ("success", "good", "collided")}
        S["arms"][lab.strip("*")] = v
        md.append(f"| {lab} | " + " | ".join(per(v[k][lv]) for k in v for lv in LV) + " |")
    md += ["", "## Paired differences, points (95 % interval over training × stream) [each training]", "", "| comparison | level | completed | followed | collisions |", "|---|---|---|---|---|"]
    for x, y in (("astra_noise", "astra_resid"), ("astra_noise", "plain"), ("astra_resid", "plain")):
        for lv in LV:
            r = {k: diff(D, x, y, k, (lv,)) for k in ("success", "good", "collided")}
            S["diff"][f"{x} - {y} | {lv}"] = r
            md.append(f"| {x} − {y} | {lv} | " + " | ".join(fd(r[k]) for k in r) + " |")
    g = S["diff"]
    safe, fol = g["astra_noise - astra_resid | shift8"]["success"], g["astra_noise - astra_resid | exact"]["good"]
    harm = [g[f"astra_noise - plain | {lv}"]["success"] for lv in LV]
    used = {}
    for arm in ("astra_noise", "astra_resid"):
        q = [(pick(d, arm, "exact"), pick(d, arm, "shift8")) for d in D]
        used[arm] = float(np.mean([(e[k]["v"], e[k]["dur"]) != (s[k]["v"], s[k]["dur"]) for e, s in q for k in e]))
    t = dict(S_safe=bool(safe["mean"] >= 10 and safe["lo"] > 0 and all(v > 0 for v in safe["seeds"])), S_harmless=all(h["mean"] >= -5 and h["lo"] > -10 for h in harm), S_follow=bool(fol["mean"] >= -10),
             check=all(v >= .5 for v in used.values()))
    S["tests"] = dict(t, uses_position=used)
    yes = lambda b: f"**{'yes' if b else 'no'}**"
    md += ["", "## Decision rule", "", "| test | value | passes |", "|---|---|---|", f"| S-safe: completed at shift8, noise − residual ≥ +10 | {fd(safe)} | {yes(t['S_safe'])} |",
           f"| S-harmless: completed, noise − plain ≥ −5, interval > −10 | {'; '.join(fd(h) for h in harm)} | {yes(t['S_harmless'])} |", f"| S-follow: followed at exact, noise − residual ≥ −10 | {fd(fol)} | {yes(t['S_follow'])} |",
           f"| check: the choice differs between exact and shift8 in ≥ 50 % | noise {used['astra_noise']:.2f}, residual {used['astra_resid']:.2f} | {yes(t['check'])} |", "", "## What Astra chose", "",
           "| arm | level | size of the value (median, middle half) | no correction | until the row | displacement after 5 steps toward the command, cm |", "|---|---|---|---:|---:|---:|"]
    for arm in ("astra_noise", "astra_resid"):
        for lv in LV:
            M = [m for d in D for m in pick(d, arm, lv).values()]
            q = np.percentile([abs(m["v"]) for m in M], [25, 50, 75])
            md.append(f"| {LAB[arm]} | {lv} | {q[1]:.2f} ({q[0]:.2f} to {q[2]:.2f}) | {np.mean([m['v'] == 0 for m in M]):.2f} | {np.mean([m['dur'] == 'hold' and m['v'] != 0 for m in M]):.2f} | {np.median([m['dx5'] * m['S'] for m in M]):+.2f} |")
    md += ["", "## Is it the noise or only the size? Episodes by realised displacement after 5 steps (both levels)", "", "| size of the displacement | noise: n | completed | followed | residual: n | completed | followed |", "|---|" + "---:|" * 6]
    S["size"] = {}
    for lo, hi in ((0, .5), (.5, 1.5), (1.5, 3.5), (3.5, 7), (7, 99)):
        c = []
        for arm in ("astra_noise", "astra_resid"):
            M = [m for d in D for lv in LV for m in pick(d, arm, lv).values() if lo <= abs(m["dx5"]) < hi]
            c += [str(len(M))] + ([f"{np.mean([m[k] for m in M]):.2f}" for k in ("success", "good")] if M else ["–", "–"])
        S["size"][f"{lo}-{hi}"] = c
        md.append(f"| {lo} to {hi} cm | ".replace("to 99 cm", "cm and more") + " | ".join(c) + " |")
    md += ["", "## Sanity", "", f"- the policy alone gives the same gap and outcome as in the first part in {', '.join('%.2f' % d['plain_agrees'] for d in D)}; episodes reproduced {', '.join('%.2f' % d['reproduced'] for d in D)}",
           f"- Astra: {sum(d['calls'] for d in D):,} calls, {sum(d['retries'] for d in D)} repeated, {sum(d['clipped'] for d in D)} values clipped", "", "![](fig_levels.png)"]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    json.dump(S, open(out / "summary.json", "w"), indent=1)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "axes.titlesize": 11})
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 5.4))
    x = np.arange(2)
    for a_, (k, title) in zip(ax, (("success", "task completed (any gap, no collision)"), ("good", "command followed and goal reached"), ("collided", "collisions"))):
        for lab, c, ls, lw in ((LAB["plain"], COL["plain"], ":", 1.8), (LAB["ctrl"], COL["ctrl"], "--", 1.4), ("Astra → residual, full card", COL["res_once"], "--", 1.6), ("Astra → noise, full card", COL["push"], "--", 1.6),
                               (LAB["astra_resid"], COL["astra_resid"], "-", 2.6), (LAB["astra_noise"], COL["astra_noise"], "-", 2.6)):
            y = np.array([S["arms"][lab.strip("*")][k][lv] for lv in LV]).T
            m = y.mean(0)
            a_.plot(x, m, ls, marker="o" if ls != ":" else None, color=c, lw=lw, label=lab.strip("*") + (", shift-only card" if ls == "-" else ""))
            if len(y) > 1 and ls == "-":
                a_.fill_between(x, m - y.std(0, ddof=1), m + y.std(0, ddof=1), color=c, alpha=.16, lw=0)
        a_.set_xticks(x, ["exact", "shifted 8 cm"])
        a_.set(xlim=(-.15, 1.15), ylim=(0, 1.02), xlabel="what Astra knows")
        a_.set_title(title)
        a_.grid(axis="y", color="#ececec")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9.5)
    fig.suptitle(f"Mean ± sample SD over {len(D)} training(s)", x=.01, ha="left", fontsize=10.5)
    fig.tight_layout(rect=(0, .1, 1, .97))
    fig.savefig(out / "fig_levels.png", dpi=115)
    plt.close(fig)
    print("\n".join(md))


if __name__ == "__main__":
    main()
