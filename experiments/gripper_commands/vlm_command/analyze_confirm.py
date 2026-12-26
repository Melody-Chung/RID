"""vlm_command-confirm analysis (CPU), rules in DESIGN_once_weak_confirm.md: the weak-VLM result on 96 new starts, with a residual that must choose a time.

    python -m experiments.gripper_commands.vlm_command.analyze_confirm --run runs/gripper_commands/vlm_command/once_weak_confirm/full --out runs/gripper_commands/vlm_command/once_weak_confirm/report"""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.gripper_commands.vlm_command.analyze import med, rate
from experiments.gripper_commands.vlm_command.analyze_once import pair
from experiments.gripper_commands.vlm_command.analyze_weak import load

N, R, M, S24 = "once_pos_noise", "once_pos_resid", "once_pos_resid_must", "resid_24"
NAMES = {"pi0": "π0 alone", N: "weak VLM, noise", R: "weak VLM, residual", M: "weak VLM, residual, must choose a time", S24: "no VLM: residual `close` from step 24"}
KEEP = (("all", lambda k: True), ("soup", lambda k: k[0] == 46), ("ketchup", lambda k: k[0] == 58), ("10 cm", lambda k: k[2] == 10), ("15 cm", lambda k: k[2] == 15))


def verdicts(primary, key):
    lo, hi = primary["ci"]
    v1 = "confirmed" if lo > 0 and primary["p"] < .05 else "reversed" if hi < 0 and primary["p"] < .05 else "not confirmed"
    lo, hi = key["ci"]
    v2 = "noise still wins" if lo > 0 and key["p"] < .05 else "residual wins" if hi < 0 and key["p"] < .05 else "gap gone" if hi < .10 else "undecided"
    return v1, v2 + ("" if v1 == "confirmed" else " (descriptive: the primary is not confirmed)")


def figure(X, pairs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted = "#202124", "#80868B"
    fig, (a, d) = plt.subplots(1, 2, figsize=(11.5, 4.3), width_ratios=(1.35, 1))
    ticks = {"pi0": "π0 alone", N: "weak VLM\nnoise", R: "weak VLM\nresidual", M: "weak VLM\nresidual,\nmust choose\na time", S24: "no VLM\nresidual,\nclose at\nstep 24"}
    for i, (arm, tick) in enumerate(ticks.items()):
        v = [r["success"] for r in X[arm].values()]
        n, q = len(v), np.mean(v)
        m, w = (sum(v) + 1.92) / (n + 3.84), 1.96 * (n * q * (1 - q) + .96) ** .5 / (n + 3.84)
        a.bar(i, q, .5, color=muted if arm == "pi0" else "#2E5394" if arm == N else "#D94A86")
        a.errorbar(i, q, yerr=[[max(0, q - m + w)], [max(0, m + w - q)]], color=ink, capsize=3, lw=1.2)
        a.text(i, m + w + .02, f"{q:.2f}", ha="center", color=ink)
    a.set_xticks(range(len(ticks)), ticks.values(), fontsize=9)
    a.set(ylim=(0, 1), ylabel="success")
    a.set_title(f"Success, {n} new starts per arm", loc="left", fontsize=11)
    names = ["must choose a time" if b == M else "close at step 24, no VLM" if b == S24 else "same prompt as before" for b in (R, M, S24)]
    for y, (b, nm) in enumerate(zip((R, M, S24), names)):
        v = pairs[(N, b)]
        d.plot(v["ci"], [-y, -y], color="#2E5394", lw=2, solid_capstyle="round")
        d.plot(v["diff"], -y, "o", color="#2E5394", ms=9)
        d.text(v["diff"], -y + .14, f"{v['diff']:+.2f}", ha="center", color=ink)
        names[y] += f"\nonly noise {v['only_first']}, only residual {v['only_second']}"
    d.axvline(0, color=muted, lw=1)
    d.set_yticks([0, -1, -2], names, fontsize=9)
    d.set(ylim=(-2.5, .6), xlabel="success of noise minus success of residual")
    lim = max(.3, *(abs(x) + .05 for b in (R, M, S24) for x in pairs[(N, b)]["ci"]))
    d.set_xlim(-lim, lim)
    d.set_title("Noise minus each residual (95 % interval)", loc="left", fontsize=11)
    for x in (a, d):
        x.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    out = Path(args.out)
    assert not (out / "summary.json").exists(), f"{out} already has a summary"
    out.mkdir(parents=True, exist_ok=True)
    X, bad = load(args.run)
    n = {a: len(X.get(a, {})) for a in NAMES}
    assert min(n.values()) and all(set(X[a]) == set(X["pi0"]) for a in NAMES), f"the arms do not cover the same starts: {n}"
    P = {(a, b): pair(X, a, b, KEEP[0][1]) for a, b in ((N, R), (N, M), (N, S24), (M, R), (S24, R), *((a, "pi0") for a in (N, R, M, S24)))}
    v1, v2 = verdicts(P[(N, R)], P[(N, M)])
    md = ["# vlm_command-confirm: the weak-VLM result on new starts", "", "Weak model gpt-5.6-luna (effort low), one call per grasp, positions given, hand 10–15 cm above the object, seeds 122–145 "
          "(initial states 22–45, not used by scripted_command / vlm_command). Design and rules: `experiments/gripper_commands/vlm_command/DESIGN_once_weak_confirm.md`.", "",
          "| arm | all | soup | ketchup | 10 cm | 15 cm | close / open / none | start step, median [quartiles] | hand above object then (cm) | closed on nothing |", "|---|---|---:|---:|---:|---:|---:|---|---:|---:|"]
    J = dict(arms={}, verdicts=dict(primary=v1, key_secondary=v2), pairs={})
    for a, name in NAMES.items():
        V = X[a]
        c = [sum(r["command"] == q for r in V.values()) for q in ("close", "open", "none")]
        go = [r for r in V.values() if r["command"] != "none"]
        q = "–" if not go else "{:.0f} [{:.0f}, {:.0f}]".format(*np.percentile([r["start_step"] for r in go], [50, 25, 75]))
        md.append(f"| {name} | {rate([r['success'] for r in V.values()])} | " + " | ".join(f"{np.mean([r['success'] for k, r in V.items() if f(k)]):.2f}" for _, f in KEEP[1:]) +
                  f" | {c[0]} / {c[1]} / {c[2]} | {q} | {med([r['height_at_start'] for r in go])} | {np.mean([r['closed_on_nothing'] for r in V.values()]):.2f} |")
        J["arms"][a] = dict(n=len(V), success=float(np.mean([r["success"] for r in V.values()])), commands=c)
    row = lambda a, b, v: f"| {NAMES[a]} − {NAMES[b]} | {v['n']} | {v['first']:.2f} | {v['second']:.2f} | {v['diff']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}] | {v['only_first']} / {v['only_second']} | {v['p']:.3g} |"
    head = ["| first − second | n | first | second | difference [95 %] | only first / only second | p |", "|---|---:|---:|---:|---|---:|---:|"]
    md += ["", f"## 1. Primary: **{v1}**", "", *head, row(N, R, P[(N, R)]), "", f"## 2. Key secondary: **{v2}**", "", *head, row(N, M, P[(N, M)]),
           "", "## 3. Descriptive (not corrected)", "", *head, *(row(a, b, v) for (a, b), v in list(P.items())[2:])]
    md += ["", "By object and height:", "", "| first − second | starts | n | first | second | difference [95 %] | only first / only second |", "|---|---|---:|---:|---:|---|---:|"]
    for a, b in ((N, R), (N, M), (N, S24)):
        for lab, f in KEEP[1:]:
            v = pair(X, a, b, f)
            md.append(f"| {NAMES[a]} − {NAMES[b]} | {lab} | {v['n']} | {v['first']:.2f} | {v['second']:.2f} | {v['diff']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}] | {v['only_first']} / {v['only_second']} |")
    md += ["", "Split by the weak model's answer on the residual route with the old prompt (post hoc, as in ONCE_WEAK):", "", "| answer | n | noise | residual | residual, must choose | π0 alone |", "|---|---:|---:|---:|---:|---:|"]
    for c in ("none", "close", "open"):
        K = [k for k, r in X[R].items() if r["command"] == c]
        if K:
            md.append(f"| {c} | {len(K)} | " + " | ".join(f"{np.mean([X[a][k]['success'] for k in K]):.2f}" for a in (N, R, M, "pi0")) + " |")
    calls = [r for a in (N, R, M) for r in X[a].values()]
    dev = max(float(np.abs(np.array(r["base0"]) - X["pi0"][k]["base0"]).max()) for a in NAMES for k, r in X[a].items())
    J["pairs"] = {f"{a} - {b}": v for (a, b), v in P.items()}
    J["checks"] = dict(first_chunk_max_diff=dev, setup_failed=bad, calls=len(calls), failed_calls=sum(r["failed_calls"] for r in calls), models=sorted({r["model"] for r in calls}),
                       noise_answers=sorted({f"{r['command']}@{r['start_step']}" for r in X[N].values()}))
    md += ["", f"Checks: first un-pushed chunk equal across the arms of a start, max |Δa| = {dev:.1e}; setup failures {bad} rows; {len(calls)} calls ({', '.join(J['checks']['models'])}), "
           f"failed {J['checks']['failed_calls']}; answers on the noise route: {', '.join(J['checks']['noise_answers'])}."]
    figure(X, P, out / "fig_confirm.png")
    (out / "summary.json").write_text(json.dumps(J, indent=1) + "\n")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
