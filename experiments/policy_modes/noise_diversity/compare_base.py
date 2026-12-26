"""noise_diversity (base model) S3: pi0.5 base vs pi0.5-DROID noise diversity on the same DROID frames and noises (noise_diversity metrics).

Usage: python -m experiments.policy_modes.noise_diversity.compare_base --base runs/policy_modes/noise_diversity/base/pi05_base.npz \
          --droid-root runs/policy_modes/noise_diversity/finetuned --out runs/policy_modes/noise_diversity/base/report
Writes summary.md, summary.json, fig_base_vs_finetuned.png. Refuses to overwrite an existing summary.json.
"""

import argparse
import json
from math import comb
from pathlib import Path

import numpy as np

from experiments.policy_modes.noise_diversity import analyze as A15

NAMES = {"pi05_droid": "pi0.5-DROID (fine-tuned)", "pi05_base": "pi0.5 base"}
AGREE = 0.7


def sign_p(k, n):
    """Two-sided exact sign test."""
    if n == 0:
        return 1.0
    t = sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return float(min(1.0, 2 * t))


def cos_rows(a, b):
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)


def load(npz, name, calib, frames):
    root = Path(npz).parent
    rows, J, logged = A15.load_droid(root, name, calib, frames)
    sanity = json.load(open(root / f"{name}_sanity.json"))
    return rows, J, logged, sanity


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--droid-root", default="runs/policy_modes/noise_diversity/finetuned")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise SystemExit(f"{out}/summary.json exists; use a new --out")
    droot = Path(a.droid_root)
    calib = json.load(open(droot / "calib.json"))
    frames = np.load(droot / "frames.npz")
    data = {"pi05_droid": load(droot / "pi05_droid.npz", "pi05_droid", calib, frames),
            "pi05_base": load(a.base, "pi05_base", calib, frames)}
    n = min(len(d[0]) for d in data.values())
    zd = np.load(droot / "pi05_droid.npz")["z"][:n]
    zb = np.load(a.base)["z"][:n]
    same_noise = bool(np.array_equal(zd, zb))

    rng = np.random.default_rng(0)
    res, ms, mean_d = {}, {}, {}
    logged = data["pi05_droid"][2][:n]
    for k, (rows, J, _, sanity) in data.items():
        rows = rows[:n]
        ms[k] = [A15.state_metrics(D, g, Zf, rng) for D, g, Zf in rows]
        res[k], _ = A15.summarize(ms[k], J)
        mean_d[k] = np.stack([r[0].mean(0) for r in rows])
        ok = np.linalg.norm(logged, axis=1) > 1.0
        c = cos_rows(mean_d[k], logged)
        res[k]["logged_cos_median"] = float(np.median(c[ok]))
        res[k]["logged_n"] = int(ok.sum())
        res[k]["first_action_cos_median"] = sanity["first_action_cos_median"]
        res[k]["det_max"] = sanity["det_max"]
        res[k]["agree"] = (c > AGREE) | ~ok          # states without logged motion are kept

    # paired comparisons
    pb = np.array([m["pc1"] for m in ms["pi05_base"]])
    pd = np.array([m["pc1"] for m in ms["pi05_droid"]])
    ratio = pb / pd
    up = int((ratio > 1).sum())
    cb = np.array([m["choice"] for m in ms["pi05_base"]])
    cd = np.array([m["choice"] for m in ms["pi05_droid"]])
    only_b, only_d = int((cb & ~cd).sum()), int((~cb & cd).sum())
    both_agree = res["pi05_base"]["agree"] & res["pi05_droid"]["agree"]
    sub = {k: dict(n=int(both_agree.sum()),
                   pc1=float(np.median([m["pc1"] for m, s in zip(ms[k], both_agree) if s])),
                   choice=float(np.mean([m["choice"] for m, s in zip(ms[k], both_agree) if s])))
           for k in ms}
    model_cos = cos_rows(mean_d["pi05_base"], mean_d["pi05_droid"])
    moving = (np.linalg.norm(mean_d["pi05_droid"], axis=1) > 1.0)
    paired = dict(n=n, same_noise=same_noise, spread_ratio_median=float(np.median(ratio)),
                  spread_ratio_iqr=[float(x) for x in np.percentile(ratio, [25, 75])], base_wider=up,
                  sign_p=sign_p(up, n), choice_only_base=only_b, choice_only_droid=only_d,
                  choice_p=sign_p(only_b, only_b + only_d), agree_subset=sub,
                  base_vs_droid_mean_cos=float(np.median(model_cos[moving])),
                  base_vs_droid_mean_gap_cm=float(np.median(np.linalg.norm(mean_d["pi05_base"] - mean_d["pi05_droid"], axis=1))))

    # decision rule (DESIGN)
    rb, rd = res["pi05_base"], res["pi05_droid"]
    r = paired["spread_ratio_median"]
    narrowed = (r >= 1.5 and paired["sign_p"] < 0.01 and rb["choice"] >= rd["choice"] + 0.10
                and rb["logged_cos_median"] >= 0.8)
    not_narrowed = r < 1.25 and abs(rb["choice"] - rd["choice"]) <= 0.10
    unreliable = r >= 1.5 and rb["logged_cos_median"] < 0.8
    verdict = ("fine-tuning narrows the noise" if narrowed else "not narrowed" if not_narrowed
               else "wider but unreliable (base does not follow the data)" if unreliable else "in between (no rule met)")

    ref = json.load(open(droot / "report" / "summary.json"))
    order = ["pi05_droid", "pi05_base"]
    md = ["# noise_diversity (base model): pi0.5 base vs pi0.5-DROID, noise diversity on the same DROID frames", "",
          f"{n} droid_100 states, K = {A15.K_CMP} noises per state (the same draws for both models: {same_noise}), first "
          f"{A15.H_EXEC} steps; hand displacement in cm via Panda FK from joint velocities. pi0-LIBERO and pi0-DROID "
          "columns are copied from noise_diversity for reference (pi0, not pi0.5).", "",
          "| metric | " + " | ".join(NAMES[k] for k in order) + " | pi0-DROID (noise_diversity) | pi0-LIBERO (noise_diversity) |",
          "|---|" + "---:|" * (len(order) + 2)]
    rowsdef = [("median abs(mean motion) cm", "motion", "{:.2f}"), ("median spread: PC1 sd cm", "pc1", "{:.2f}"),
               ("p90 spread cm", "pc1_p90", "{:.2f}"), ("median spread / motion", "rel", "{:.2f}"),
               ("states with gripper split >= 20 %", "gsplit", "{:.0%}"), ("real choice (primitives def.)", "choice", "{:.0%}"),
               ("  of which motion modes", "choice_motion", "{:.0%}"),
               ("scale-free bimodal or gripper split", "choice_sf", "{:.0%}"),
               ("choice states scored", "sep_n", "{:.0f}"), ("noise -> mode accuracy (median)", "sep_acc", "{:.0%}"),
               ("majority guess (median)", "sep_maj", "{:.0%}"), ("Jacobian states", "jac_n", "{:.0f}"),
               ("Jacobian same-dim share", "jac_dim_diag", "{:.2f}"), ("Jacobian within +-2 steps", "jac_near2", "{:.2f}"),
               ("Jacobian gain", "jac_gain", "{:.2f}"), ("Jacobian non-linearity", "jac_nonlin", "{:.2f}"),
               ("Jacobian effective rank", "jac_eff_rank", "{:.1f}"),
               ("cos(mean 8-step motion, logged)", "logged_cos_median", "{:+.2f}")]

    def f(fmt, v):
        return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else fmt.format(v)

    for label, key, fmt in rowsdef:
        md.append(f"| {label} | " + " | ".join(f(fmt, res[k].get(key)) for k in order) + " | "
                  + " | ".join(f(fmt, ref[m].get(key)) for m in ("pi0-DROID", "pi0-LIBERO")) + " |")
    md += ["", "## Paired, state by state (base vs fine-tuned)", "",
           f"- spread ratio base / DROID: median {paired['spread_ratio_median']:.2f} (IQR "
           f"{paired['spread_ratio_iqr'][0]:.2f}-{paired['spread_ratio_iqr'][1]:.2f}); base wider on {up}/{n} states, "
           f"sign test p {paired['sign_p']:.2g}",
           f"- real choice only in base: {only_b} states, only in DROID: {only_d} (p {paired['choice_p']:.2g})",
           f"- where the two models go: cos of their mean 8-step motions {paired['base_vs_droid_mean_cos']:+.2f} (median, "
           f"states where DROID moves > 1 cm); gap between the means {paired['base_vs_droid_mean_gap_cm']:.2f} cm",
           f"- states where both models agree with the log (cos > {AGREE}) or the log does not move: n = {sub['pi05_base']['n']}; "
           f"spread base {sub['pi05_base']['pc1']:.2f} vs DROID {sub['pi05_droid']['pc1']:.2f} cm; real choice base "
           f"{sub['pi05_base']['choice']:.0%} vs DROID {sub['pi05_droid']['choice']:.0%}",
           "", "## Decision rule", "",
           f"- fine-tuning narrows (ratio >= 1.5, p < 0.01, choice +10, base cos >= 0.8): {'YES' if narrowed else 'NO'}",
           f"- not narrowed (ratio < 1.25, choice within 10): {'YES' if not_narrowed else 'NO'}",
           f"- wider but unreliable (ratio >= 1.5, base cos < 0.8): {'YES' if unreliable else 'NO'}",
           f"- **verdict: {verdict}**", "", "## Sanity", "",
           "; ".join(f"{NAMES[k]}: same noise twice -> max diff {res[k]['det_max']:.2g}, cos(first action, logged joint "
                     f"velocity) {res[k]['first_action_cos_median']:+.2f}" for k in order),
           f"- noises identical across models: {same_noise}"]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    js = {k: {kk: vv for kk, vv in v.items() if kk != "agree"} for k, v in res.items()}
    json.dump(dict(models=js, paired=paired, verdict=verdict), open(out / "summary.json", "w"), indent=2)
    figure(out / "fig_base_vs_finetuned.png", res, ms, pb, pd, order)
    print("\n".join(md))


def figure(path, res, ms, pb, pd, order):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C = {"pi05_droid": "#00b894", "pi05_base": "#8e44ad"}
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.9))
    for k in order:
        v = np.sort([m["pc1"] for m in ms[k]])
        ax[0].plot(v, np.linspace(0, 1, len(v)), color=C[k], lw=2, label=f"{NAMES[k]} (median {np.median(v):.2f})")
    ax[0].set_xscale("log"); ax[0].set_xlabel("spread: PC1 sd of 32 samples (cm, log)"); ax[0].set_ylabel("share of states <= x")
    ax[0].legend(fontsize=7, frameon=False); ax[0].set_title("(a) spread per state", loc="left", fontsize=9)
    ax[1].scatter(pd, pb, s=10, color="#555555")
    lo, hi = min(pd.min(), pb.min()), max(pd.max(), pb.max())
    ax[1].plot([lo, hi], [lo, hi], "k--", lw=0.8)
    ax[1].set_xscale("log"); ax[1].set_yscale("log")
    ax[1].set_xlabel("pi0.5-DROID spread (cm)"); ax[1].set_ylabel("pi0.5 base spread (cm)")
    ax[1].set_title("(b) same state, same noises", loc="left", fontsize=9)
    keys = (("choice", "real choice"), ("gsplit", "gripper split"), ("choice_motion", "motion modes"))
    w = 0.38
    for j, k in enumerate(order):
        ax[2].bar(np.arange(len(keys)) + (j - 0.5) * w, [res[k][kk] for kk, _ in keys], w * 0.92, color=C[k], label=NAMES[k])
    ax[2].set_xticks(np.arange(len(keys)), [l for _, l in keys]); ax[2].set_ylabel("share of states")
    ax[2].legend(fontsize=7, frameon=False); ax[2].set_title("(c) states with more than one mode", loc="left", fontsize=9)
    keys = (("jac_dim_diag", "same dim"), ("jac_near2", "within +-2 steps"), ("jac_nonlin", "non-linearity"))
    for j, k in enumerate(order):
        ax[3].bar(np.arange(len(keys)) + (j - 0.5) * w, [res[k][kk] for kk, _ in keys], w * 0.92, color=C[k], label=NAMES[k])
    ax[3].set_xticks(np.arange(len(keys)), [l for _, l in keys])
    ax[3].set_title("(d) noise -> action Jacobian", loc="left", fontsize=9)
    for x in ax:
        for sp in ("top", "right"):
            x.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    main()
