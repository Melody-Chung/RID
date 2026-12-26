"""vlm_command-once-weak analysis (CPU), rule in DESIGN_once_weak.md: the single call from a weak GPT model against Astra, on the same starts.

    python -m experiments.gripper_commands.vlm_command.analyze_weak --weak runs/gripper_commands/vlm_command/once_weak/full --astra runs/gripper_commands/vlm_command/once/full --out runs/gripper_commands/vlm_command/once_weak/report"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from experiments.gripper_commands.vlm_command.analyze import med, rate
from experiments.gripper_commands.vlm_command.analyze_once import PRIMARY, pair

CALLS = [a for p in PRIMARY for a in p]
INFO = dict(pos="positions", img="images only")
label = lambda a: f"one call ({INFO[a.split('_')[1]]}), {'noise' if a.endswith('noise') else 'residual'}"
far = lambda k: k[2] >= 10


def load(folder):
    R, bad = {}, 0
    for f in sorted(glob.glob(f"{folder}/b*/*/rows.jsonl")):
        for r in map(json.loads, open(f)):
            if "setup_failed" in r:
                bad += 1
            else:
                R.setdefault(r["arm"], {})[(r["task"], r["seed"], r["h"])] = r
    return R, bad


def gap_change(W, A, a, b, keep):
    """(noise − residual) with the weak model minus the same gap with Astra; bootstrap over task × seed."""
    S = sorted(k for k in W[a] if keep(k) and all(k in x for x in (W[b], A[a], A[b])))
    d = np.array([(int(W[a][k]["success"]) - W[b][k]["success"]) - (int(A[a][k]["success"]) - A[b][k]["success"]) for k in S], float)
    cl = np.array([f"{k[0]}-{k[1]}" for k in S])
    u = np.unique(cl)
    s, n = np.array([d[cl == c].sum() for c in u]), np.array([(cl == c).sum() for c in u])
    i = np.random.default_rng(0).integers(0, len(u), (10000, len(u)))
    return dict(n=len(S), diff=float(d.mean()), ci=[float(x) for x in np.percentile(s[i].sum(1) / n[i].sum(1), [2.5, 97.5])])


def figure(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = [("no VLM:\n`close` at step 0", ("noise_now", "resid_now"), "A")] + [(f"{who}\n{INFO[i]}", (f"once_{i}_noise", f"once_{i}_resid"), src)
                                                                               for i in ("pos", "img") for who, src in (("weak GPT", "W"), ("Astra", "A"))]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    p0 = [r["success"] for k, r in rows["A"]["pi0"].items() if far(k)]
    ax.axhline(np.mean(p0), color="#80868B", ls="--", lw=1.3, label=f"π0 alone (n={len(p0)})")
    for g, (_, arms, src) in enumerate(groups):
        for j, (arm, col) in enumerate(zip(arms, ("#2E5394", "#D94A86"))):
            v = [r["success"] for k, r in rows[src][arm].items() if far(k)]
            n, q = len(v), np.mean(v)
            m, w = (sum(v) + 1.92) / (n + 3.84), 1.96 * (n * q * (1 - q) + .96) ** .5 / (n + 3.84)
            x = g + (j - .5) * .36
            ax.bar(x, q, .33, color=col, label=("command as noise", "command as residual")[j] if g == 0 else None)
            ax.errorbar(x, q, yerr=[[max(0, q - m + w)], [max(0, m + w - q)]], color="#202124", capsize=3, lw=1.2)
            ax.text(x, m + w + .02, f"{q:.2f}", ha="center", fontsize=10)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.set(ylim=(0, 1.12), ylabel="success", title="One gripper command per grasp, hand 10–15 cm above the object (95 % interval)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weak", required=True)
    p.add_argument("--astra", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    out = Path(args.out)
    assert not (out / "summary.json").exists(), f"{out} already has a summary"
    out.mkdir(parents=True, exist_ok=True)
    (W, bad), (A, _) = load(args.weak), load(args.astra)
    model = sorted({r["model"] for a in CALLS for r in W[a].values()})
    base = {k: v for k, v in A.items() if not k.startswith("once")}
    line = lambda v: f"{v['first']:.2f} | {v['second']:.2f} | {v['diff']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}] | {v['only_first']} / {v['only_second']}"
    J = dict(model=model, arms={}, primary={}, secondary={})
    md = ["# vlm_command-once-weak: one call per grasp from a weak GPT model, noise vs residual", "", f"Weak model: {', '.join(model)} (effort low); Astra: gpt-6.3-astra (medium), same starts. "
          "Design and rule: `experiments/gripper_commands/vlm_command/DESIGN_once_weak.md`.", "",
          "| commander | arm | all | far (10–15 cm) | 5 cm | soup (46), far | ketchup (58), far | close / open / none | start step (median) | hand above object then (cm) | closed on nothing |",
          "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for who, R, arms in (("none", base, ("pi0", "noise_now", "resid_now")), ("weak", W, CALLS), ("Astra", A, CALLS)):
        for a in arms:
            V = R[a]
            m = lambda keep: f"{np.mean([r['success'] for k, r in V.items() if keep(k)]):.2f}"
            c = [sum(r["command"] == q for r in V.values()) for q in ("close", "open", "none")]
            go = [r for r in V.values() if r["command"] != "none"]
            name = dict(pi0="π0 alone", noise_now="close at step 0, noise", resid_now="close at step 0, residual").get(a) or label(a)
            md.append(f"| {who} | {name} | {rate([r['success'] for r in V.values()])} | {rate([r['success'] for k, r in V.items() if far(k)])} | {m(lambda k: not far(k))} | "
                      f"{m(lambda k: far(k) and k[0] == 46)} | {m(lambda k: far(k) and k[0] == 58)} | {c[0]} / {c[1]} / {c[2]} | {med([r['start_step'] for r in go])} | "
                      f"{med([r['height_at_start'] for r in go])} | {np.mean([r['closed_on_nothing'] for r in V.values()]):.2f} |")
            J["arms"][f"{who}:{a}"] = dict(n=len(V), success=float(np.mean([r["success"] for r in V.values()])), far=float(m(far)), commands=c)
    P = {f"{a}-{b}": pair(W, a, b, far) for a, b in PRIMARY}
    prev, order = 0.0, sorted(P, key=lambda k: P[k]["p"])
    for i, k in enumerate(order):                       # Holm
        prev = P[k]["p_holm"] = max(prev, min(1.0, P[k]["p"] * (len(order) - i)))
        lo, hi = P[k]["ci"]
        P[k]["verdict"] = "noise > residual" if lo > 0 and prev < .05 else "residual > noise" if hi < 0 and prev < .05 else "no difference shown"
    J["primary"] = P
    md += ["", "## Primary: weak model, far starts", "", "| noise − residual | n | noise | residual | difference [95 %] | only noise / only residual | p (Holm) | verdict |", "|---|---:|---:|---:|---|---:|---:|---|"]
    md += [f"| {INFO[k.split('_')[1]]} | {v['n']} | {line(v)} | {v['p_holm']:.3g} | **{v['verdict']}** |" for k, v in P.items()]
    md += ["", "## Secondary (not corrected)", "", "| first − second | starts | n | first | second | difference [95 %] | only first / second | p |", "|---|---|---:|---:|---:|---|---:|---:|"]
    X = {**{f"weak:{a}": W[a] for a in CALLS}, **{f"Astra:{a}": A[a] for a in CALLS}, **base}
    todo = [(f"weak:{a}", f"weak:{b}") for a, b in PRIMARY] + [(f"weak:{a}", f"Astra:{a}") for a in CALLS] + [(f"weak:{a}", "pi0") for a in CALLS]
    for a, b in todo:
        for lab, keep in (("all", lambda k: True), ("far", far), ("5 cm", lambda k: not far(k)), ("far, soup", lambda k: far(k) and k[0] == 46), ("far, ketchup", lambda k: far(k) and k[0] == 58)):
            v = J["secondary"][f"{a} - {b} | {lab}"] = pair(X, a, b, keep)
            nm = lambda s: "π0 alone" if s == "pi0" else f"{s.split(':')[0]}, {label(s.split(':')[1])}"
            md.append(f"| {nm(a)} − {nm(b)} | {lab} | {v['n']} | {line(v)} | {v['p']:.3g} |")
    md += ["", "Gap change = (noise − residual) with the weak model minus the same gap with Astra, far starts:"]
    for a, b in PRIMARY:
        g = J["secondary"][f"gap change {a}"] = gap_change(W, A, a, b, far)
        md.append(f"- {INFO[a.split('_')[1]]}: {g['diff']:+.2f} [{g['ci'][0]:+.2f}, {g['ci'][1]:+.2f}] (n = {g['n']})")
    dev = max(float(np.abs(np.array(r["base0"]) - A["pi0"][k]["base0"]).max()) for a in CALLS for k, r in W[a].items())
    calls = [r for a in CALLS for r in W[a].values()]
    J["checks"] = dict(first_chunk_max_diff_to_astra_run=dev, setup_failed=bad, calls=len(calls), failed_calls=sum(r["failed_calls"] for r in calls), median_call_s=float(np.median([r["seconds"] for r in calls if r["seconds"]])))
    md += ["", f"Checks: first un-pushed chunk against the Astra run, max |Δa| = {dev:.1e}; setup failures {bad} rows; {len(calls)} calls, median {J['checks']['median_call_s']:.1f} s, failed {J['checks']['failed_calls']}."]
    figure(dict(W=W, A=A), out / "fig_weak.png")
    (out / "summary.json").write_text(json.dumps(J, indent=1) + "\n")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
