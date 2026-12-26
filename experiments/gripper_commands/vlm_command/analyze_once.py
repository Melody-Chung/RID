"""vlm_command-once analysis (CPU), rule in DESIGN_once.md: python -m experiments.gripper_commands.vlm_command.analyze_once --run runs/gripper_commands/vlm_command/once/full --out runs/gripper_commands/vlm_command/once/report"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from experiments.gripper_commands.vlm_command.analyze import mcnemar, med, rate

NAMES = {"pi0": "π0 alone", "noise_now": "close at step 0, noise", "resid_now": "close at step 0, residual",
         "once_pos_noise": "one call (positions), noise", "once_pos_resid": "one call (positions), residual",
         "once_img_noise": "one call (images only), noise", "once_img_resid": "one call (images only), residual"}
PRIMARY = [("once_pos_noise", "once_pos_resid"), ("once_img_noise", "once_img_resid")]
PAIRS = PRIMARY + [("noise_now", "resid_now")] + [(a, "pi0") for a in NAMES if a.startswith("once")]


def pair(R, a, b, keep):
    S = sorted(k for k in set(R.get(a, {})) & set(R.get(b, {})) if keep(k))
    if not S:
        return None
    x, y = np.array([R[a][s]["success"] for s in S], int), np.array([R[b][s]["success"] for s in S], int)
    d, cl = x - y, np.array([f"{s[0]}-{s[1]}" for s in S])
    u = np.unique(cl)
    s, n = np.array([d[cl == c].sum() for c in u]), np.array([(cl == c).sum() for c in u])
    i = np.random.default_rng(0).integers(0, len(u), (10000, len(u)))
    lo, hi = np.percentile(s[i].sum(1) / n[i].sum(1), [2.5, 97.5])
    f, g = int((d > 0).sum()), int((d < 0).sum())
    return dict(n=len(S), clusters=len(u), first=float(x.mean()), second=float(y.mean()), diff=float(d.mean()), ci=[float(lo), float(hi)],
                only_first=f, only_second=g, p=mcnemar(f, g))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    out = Path(args.out)
    assert not (out / "summary.json").exists(), f"{out} already has a summary"
    out.mkdir(parents=True, exist_ok=True)
    every = [json.loads(x) for f in sorted(glob.glob(f"{args.run}/*/rows.jsonl")) for x in open(f)]
    rows = [r for r in every if "setup_failed" not in r]
    R = {}
    for r in rows:
        R.setdefault(r["arm"], {})[(r["task"], r["seed"], r["h"])] = r
    H, T = sorted({r["h"] for r in rows}), sorted({r["task"] for r in rows})
    md = ["# vlm_command-once: one Astra call per grasp, noise vs residual", "", "Design and rule: `experiments/gripper_commands/vlm_command/DESIGN_once.md`.", "",
          "| arm | all | " + " | ".join(f"{h:g} cm" for h in H) + " | " + " | ".join(f"task {t}" for t in T) +
          " | close / open / none | start step (median) | hand above object then (cm) | closed on nothing | \\|z\\|²/n |", "|---|---|" + "---:|" * (len(H) + len(T) + 5)]
    J = dict(arms={}, primary={}, pairs={})
    for a, name in NAMES.items():
        A = list(R.get(a, {}).values())
        if not A:
            continue
        m = lambda f: f"{np.mean([r['success'] for r in A if f(r)]):.2f}" if any(f(r) for r in A) else "–"
        c = [sum(r["command"] == q for r in A) for q in ("close", "open", "none")]
        go = [r for r in A if r["command"] != "none"]
        md.append(f"| {name} | {rate([r['success'] for r in A])} | " + " | ".join(m(lambda r, h=h: r["h"] == h) for h in H) + " | " +
                  " | ".join(m(lambda r, t=t: r["task"] == t) for t in T) + f" | {c[0]} / {c[1]} / {c[2]} | {med([r['start_step'] for r in go])} | "
                  f"{med([r['height_at_start'] for r in go])} | {np.mean([r['closed_on_nothing'] for r in A]):.2f} | {np.mean([r['typ'] for r in A]):.2f} |")
        J["arms"][a] = dict(n=len(A), success=float(np.mean([r["success"] for r in A])), by_height={f"{h:g}": m(lambda r, h=h: r["h"] == h) for h in H})
    far = lambda k: k[2] >= 10
    P = {f"{a}-{b}": pair(R, a, b, far) for a, b in PRIMARY}
    P = {k: v for k, v in P.items() if v}
    order = sorted(P, key=lambda k: P[k]["p"])
    prev = 0.0
    for i, k in enumerate(order):                       # Holm
        prev = P[k]["p_holm"] = max(prev, min(1.0, P[k]["p"] * (len(order) - i)))
        lo, hi = P[k]["ci"]
        P[k]["verdict"] = ("noise > residual" if lo > 0 and P[k]["p_holm"] < .05 else "residual > noise" if hi < 0 and P[k]["p_holm"] < .05
                           else "no difference shown")
    J["primary"] = P
    md += ["", "## Primary: far starts (10 and 15 cm)", "", "| noise arm − residual arm | n | noise | residual | difference [95 %] | only noise / only residual | p (Holm) | verdict |",
           "|---|---:|---:|---:|---|---:|---:|---|"]
    md += [f"| {k} | {v['n']} | {v['first']:.2f} | {v['second']:.2f} | {v['diff']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}] | {v['only_first']} / {v['only_second']} | "
           f"{v['p_holm']:.3g} | **{v['verdict']}** |" for k, v in P.items()]
    md += ["", "## Secondary (not corrected)", "", "| first − second | starts | n | first | second | difference [95 %] | only first / second | p |", "|---|---|---:|---:|---:|---|---:|---:|"]
    sets = [("all", lambda k: True), ("far", far), ("5 cm", lambda k: k[2] < 10)] + [(f"far, task {t}", lambda k, t=t: far(k) and k[0] == t) for t in T]
    for a, b in PAIRS:
        for lab, keep in sets:
            v = pair(R, a, b, keep)
            if v:
                J["pairs"][f"{a}-{b} | {lab}"] = v
                md.append(f"| {NAMES[a]} − {NAMES[b]} | {lab} | {v['n']} | {v['first']:.2f} | {v['second']:.2f} | {v['diff']:+.2f} "
                          f"[{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}] | {v['only_first']} / {v['only_second']} | {v['p']:.3g} |")
    base = {}
    for r in rows:
        base.setdefault((r["task"], r["seed"], r["h"]), []).append(r["base0"])
    dev = max(float(np.ptp(np.array(v), axis=0).max()) for v in base.values())
    sec = [r["seconds"] for r in rows if r.get("seconds")]
    J["checks"] = dict(first_chunk_max_diff=dev, setup_failed=len(every) - len(rows), failed_calls=sum(r["failed_calls"] for r in rows), calls=len(sec),
                       median_call_s=float(np.median(sec)) if sec else None)
    md += ["", f"Checks: first un-pushed chunk equal across the arms of a start, max |Δa| = {dev:.1e}; setup failures {J['checks']['setup_failed']} rows; "
           f"Astra {len(sec)} calls, median {med(sec)} s, failed {J['checks']['failed_calls']}."]
    (out / "summary.json").write_text(json.dumps(J, indent=1) + "\n")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
