"""vlm_command analysis (CPU): success per arm, paired noise - residual differences with the DESIGN.md decision rule, sanity checks.

    CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu analyze experiments.gripper_commands.vlm_command.analyze \
        --grip 'runs/gripper_commands/vlm_command/grip/*' --speed 'runs/gripper_commands/vlm_command/speed/*' --out runs/gripper_commands/vlm_command/report
"""

import argparse
import glob
import json
from math import comb, sqrt
from pathlib import Path

import numpy as np

G_ARMS = {"pi0": "π0 alone", "noise_now": "close at once, noise", "resid_now": "close at once, residual",
          "astra_pos_noise": "Astra (positions) + noise", "astra_pos_resid": "Astra (positions) + residual",
          "astra_img_noise": "Astra (images only) + noise", "astra_img_resid": "Astra (images only) + residual"}
T_ARMS = {"pi0": "π0 alone", "noise_k2": "k = 2, noise", "offset_k2": "k = 2, residual offset", "scaled_k2": "k = 2, residual scaled",
          "astra_noise": "Astra + noise", "astra_offset": "Astra + residual offset", "astra_scaled": "Astra + residual scaled"}
G_PAIRS = [("astra_pos_noise", "astra_pos_resid", True), ("astra_img_noise", "astra_img_resid", True),
           ("noise_now", "resid_now", False), ("astra_pos_noise", "pi0", False), ("astra_img_noise", "pi0", False),
           ("astra_pos_resid", "pi0", False), ("astra_img_resid", "pi0", False)]
T_PAIRS = [("astra_noise", "astra_offset", True), ("astra_noise", "astra_scaled", False), ("noise_k2", "offset_k2", False),
           ("noise_k2", "scaled_k2", False), ("astra_noise", "noise_k2", False), ("astra_offset", "offset_k2", False),
           ("astra_noise", "pi0", False), ("astra_offset", "pi0", False), ("astra_scaled", "pi0", False)]
MARGIN = 0.10


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def paired(R, a, b, keys):
    """R[arm][start] = success. Returns n, rates, difference, bootstrap 95 % interval, McNemar p, verdict."""
    S = [s for s in keys if s in R.get(a, {}) and s in R.get(b, {})]
    if not S:
        return None
    x = np.array([R[a][s] for s in S], float)
    y = np.array([R[b][s] for s in S], float)
    d = x - y
    rng = np.random.default_rng(0)
    boot = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    nb, nc = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
    p = mcnemar(nb, nc)
    verdict = ("first > second" if lo > -MARGIN and p < 0.05 and d.mean() > 0 else "first ≥ second (non-inferior)" if lo > -MARGIN
               else "second > first" if p < 0.05 and d.mean() < 0 else "no clear difference")
    return dict(n=len(S), first=float(x.mean()), second=float(y.mean()), diff=float(d.mean()), ci=[float(lo), float(hi)],
                only_first=nb, only_second=nc, p=p, verdict=verdict)


def rate(v):
    k, n = int(sum(v)), len(v)
    lo, hi = wilson(k, n)
    return f"{k}/{n} = **{k / n:.2f}** [{lo:.2f}, {hi:.2f}]" if n else "–"


def med(v):
    v = [x for x in v if x is not None]
    return f"{np.median(v):.1f}" if v else "–"


def pair_table(R, pairs, keys, names, md):
    md += ["| first | second | n | first | second | difference [95 % CI] | only first / only second | McNemar p | verdict |",
           "|---|---|---:|---:|---:|---|---:|---:|---|"]
    out = {}
    for a, b, primary in pairs:
        r = paired(R, a, b, keys)
        if r is None:
            continue
        out[f"{a}-{b}"] = r
        tag = " (primary)" if primary else ""
        md.append(f"| {names[a]}{tag} | {names[b]} | {r['n']} | {r['first']:.2f} | {r['second']:.2f} | {r['diff']:+.2f} "
                  f"[{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}] | {r['only_first']} / {r['only_second']} | {r['p']:.3g} | {r['verdict']} |")
    return out


def grip_part(rows, md, J, figdir):
    rows = [r for r in rows if "setup_failed" not in r]
    md += ["## G: gripper only (grasp and lift from above the object, 64 steps)", ""]
    if not rows:
        md.append("No rows.")
        return
    key = lambda r: (r["task"], r["seed"], r["h"])
    R = {}
    for r in rows:
        R.setdefault(r["arm"], {})[key(r)] = r["success"]
    keys = sorted({key(r) for r in rows})
    heights = sorted({r["h"] for r in rows})
    tasks = sorted({r["task"] for r in rows})
    md += ["| arm | all | " + " | ".join(f"{h:g} cm" for h in heights) + " | " + " | ".join(f"task {t}" for t in tasks)
           + " | Astra calls / start | first `close`: hand above object (cm, median) | closed on nothing | |z|²/n (dims 0–6) |",
           "|---|---|" + "---:|" * (len(heights) + len(tasks) + 4)]
    J["grip"] = dict(arms={})
    for arm, name in G_ARMS.items():
        A = [r for r in rows if r["arm"] == arm]
        if not A:
            continue
        cells = [rate([r["success"] for r in A])] + [f"{np.mean([r['success'] for r in A if r['h'] == h]):.2f}" if any(r['h'] == h for r in A)
                                                     else "–" for h in heights]
        cells += [f"{np.mean([r['success'] for r in A if r['task'] == t]):.2f}" if any(r['task'] == t for r in A) else "–" for t in tasks]
        fc = [r["first_close"]["dz"] for r in A if r.get("first_close")]
        cells += [f"{np.mean([r['calls'] for r in A]):.1f}", f"{med(fc)} (n={len(fc)})", f"{np.mean([r['closed_on_nothing'] for r in A]):.2f}",
                  f"{np.mean([r['typ'] for r in A]):.2f}"]
        md.append(f"| {name} | " + " | ".join(cells) + " |")
        J["grip"]["arms"][arm] = dict(n=len(A), success=float(np.mean([r["success"] for r in A])),
                                      by_height={f"{h:g}": float(np.mean([r["success"] for r in A if r["h"] == h])) for h in heights
                                                 if any(r["h"] == h for r in A)})
    md += ["", "Success = at step 64 the object is ≥ 3 cm above its start and within 6 cm of the hand (scripted_command's rule); "
           "[ ] = Wilson 95 % interval. |z|²/n for N(0, I) is 1 ± 0.076 (n = 350).", "", "### Paired (same start)", ""]
    J["grip"]["paired_all"] = pair_table(R, G_PAIRS, keys, G_ARMS, md)
    for lab, hs in (("2–5 cm", (2.0, 5.0)), ("10–15 cm", (10.0, 15.0))):
        sub = [k for k in keys if k[2] in hs]
        if sub:
            md += ["", f"Start height {lab}:", ""]
            J["grip"][f"paired_{lab}"] = pair_table(R, G_PAIRS[:3], sub, G_ARMS, md)
    # sanity: the un-pushed first chunk must be equal across the arms of a start
    B = {}
    for r in rows:
        B.setdefault(key(r), []).append(np.asarray(r["base0"]))
    dev = max(float(np.abs(np.stack(v) - v[0]).max()) for v in B.values())
    calls = [c for r in rows for c in r["chunks"] if c.get("seconds") is not None]
    md += ["", f"Sanity: first chunk (before any push) equal across the arms of a start: max |Δa| = {dev:.2e}. Astra: {len(calls)} calls, "
           f"median {med([c['seconds'] for c in calls])} s, median {med([c['tokens'] for c in calls])} tokens; "
           f"failed calls {sum(r['failed_calls'] for r in rows)}; setup failures excluded."]
    J["grip"]["sanity"] = dict(first_chunk_max_dev=dev, calls=len(calls))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for ax, lvl in zip(axs, ("pos", "img")):
            for arm, col, ls in (("pi0", "0.4", "-"), ("noise_now", "#2F6BFF", ":"), ("resid_now", "#D94A86", ":"),
                                 (f"astra_{lvl}_noise", "#2F6BFF", "-"), (f"astra_{lvl}_resid", "#D94A86", "-")):
                A = [r for r in rows if r["arm"] == arm]
                if A:
                    hs = [h for h in heights if any(r["h"] == h for r in A)]
                    ax.plot(hs, [np.mean([r["success"] for r in A if r["h"] == h]) for h in hs], ls, color=col, marker="o", label=G_ARMS[arm])
            ax.set_title("Astra sees " + ("positions" if lvl == "pos" else "images only"))
            ax.set_xlabel("start height above the object (cm)")
            ax.set_ylim(-0.03, 1.03)
            ax.legend(fontsize=8)
        axs[0].set_ylabel("success")
        fig.tight_layout()
        fig.savefig(figdir / "fig_grip.png", dpi=150)
        plt.close(fig)
    except Exception as e:     # figures are optional on a smoke
        md.append(f"(figure failed: {e})")


def speed_part(rows, md, J, figdir):
    md += ["", "## T: speed only (LIBERO-Object #0 before a deadline)", ""]
    if not rows:
        md.append("No rows.")
        return
    D = sorted({r["horizon"] for r in rows})
    R = {}
    for r in rows:
        R.setdefault(r["arm"], {})[r["seed"]] = r["success"]
    keys = sorted({r["seed"] for r in rows})
    first = {r["seed"]: r["chunks"][0]["path_cm"] for r in rows if r["arm"] == "pi0" and r["chunks"]}
    md += [f"Deadline: {D} steps.", "", "| arm | success by the deadline | steps of the successes (median) | mean k | speed, first chunk vs π0 "
           "(median) | offset delivered / asked (median) | objects moved > 3 cm (mean) | Astra calls / episode | |z|²/n (dims 0–6) |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    J["speed"] = dict(deadline=D, arms={})
    for arm, name in T_ARMS.items():
        A = [r for r in rows if r["arm"] == arm]
        if not A:
            continue
        sp = [r["chunks"][0]["path_cm"] / first[r["seed"]] for r in A if r["chunks"] and first.get(r["seed"], 0) > 0.1]
        ratio = [c["offset_ratio"] for r in A for c in r["chunks"] if c["offset_ratio"] is not None]
        md.append(f"| {name} | {rate([r['success'] for r in A])} | {med([r['steps'] for r in A if r['success']])} | "
                  f"{np.mean([r['k_mean'] for r in A]):.2f} | {med(sp)} | {med(ratio)} | {np.mean([r['others_moved_3cm'] for r in A]):.2f} | "
                  f"{np.mean([r['calls'] for r in A]):.1f} | {np.mean([r['typ'] for r in A]):.2f} |")
        J["speed"]["arms"][arm] = dict(n=len(A), success=float(np.mean([r["success"] for r in A])))
    md += ["", "Speed = hand path over the first 8 steps / π0 alone's on the same start (same noise). Offset delivered = mean action "
           "offset over the executed steps projected on the asked offset (1 = exactly as asked; the residual offset arm is 1 by "
           "construction).", "", "### Paired (same start)", ""]
    J["speed"]["paired"] = pair_table(R, T_PAIRS, keys, T_ARMS, md)
    calls = [c for r in rows for c in r["chunks"] if c.get("reply") and c["reply"].get("seconds") is not None]
    md += ["", f"Astra: {len(calls)} calls, median {med([c['reply']['seconds'] for c in calls])} s; failed calls "
           f"{sum(r['failed_calls'] for r in rows)}."]
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        arms = [a for a in T_ARMS if any(r["arm"] == a for r in rows)]
        fig, ax = plt.subplots(figsize=(9, 3.6))
        for i, a in enumerate(arms):
            v = [r["success"] for r in rows if r["arm"] == a]
            p, (lo, hi) = np.mean(v), wilson(sum(v), len(v))
            col = "0.5" if a == "pi0" else "#2F6BFF" if "noise" in a else "#D94A86"
            ax.bar(i, p, color=col, alpha=1.0 if a.startswith("astra") or a == "pi0" else 0.5)
            ax.errorbar(i, p, yerr=[[p - lo], [hi - p]], color="k", capsize=4)
        ax.set_xticks(range(len(arms)), [T_ARMS[a].replace(", ", "\n").replace(" + ", "\n+ ") for a in arms], fontsize=8)
        ax.set_ylabel("success by the deadline")
        ax.set_ylim(0, 1.05)
        fig.tight_layout()
        fig.savefig(figdir / "fig_speed.png", dpi=150)
        plt.close(fig)
    except Exception as e:
        md.append(f"(figure failed: {e})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--grip", default="")
    p.add_argument("--speed", default="")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise SystemExit(f"{out}/summary.json exists; use a new --out")
    load = lambda pat: [json.loads(x) for f in sorted(glob.glob(f"{pat}/*/rows.jsonl")) for x in open(f)] if pat else []
    md, J = ["# vlm_command: Astra (gpt-6.3-astra, medium) commands only the gripper or only the speed: noise vs residual", "",
             f"Decision rule (DESIGN.md): noise ≥ residual if the paired 95 % bootstrap interval of (noise − residual) stays above "
             f"−{MARGIN:.2f}; noise > residual if also McNemar p < 0.05.", ""], {}
    grip_part(load(a.grip), md, J, out)
    if a.speed:
        speed_part(load(a.speed), md, J, out)
    else:
        md += ["", "Part T (speed) was not run: DESIGN.md, amendment 2."]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    (out / "summary.json").write_text(json.dumps(J, indent=2) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
