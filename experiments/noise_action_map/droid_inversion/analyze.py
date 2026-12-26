"""droid_inversion S3 (CPU): flow reversal on pi0-DROID / pi0.5-DROID.

    python -m experiments.noise_action_map.droid_inversion.analyze --run pi05_droid=runs/noise_action_map/droid_inversion/pi05_droid \
        --run pi0_droid=runs/noise_action_map/droid_inversion/pi0_droid --out runs/noise_action_map/droid_inversion/report
"""

import argparse
import json
from pathlib import Path

import numpy as np

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
NAME = {"pi05_droid": "pi0.5-DROID", "pi0_droid": "pi0-DROID"}
LIBERO_REF = dict(own_inverted_action_block=0.62, astra_corrections="2.9–4.3", action_error="1.18 %")


def load(path):
    r = np.load(Path(path) / "raw.npz", allow_pickle=False)
    d = {k: r[k] for k in r.files if k != "info_json"}
    d["info"] = json.loads(str(r["info_json"]))
    return d


def med(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else float("nan")


def analyze(d):
    info, H = d["info"], d["info"]["H"]
    n_ab = H * 8
    s = dict(config=info["config"], H=H, n_states=int(info["N"]), checks=info["checks"],
             prior_band=[1 - np.sqrt(2 / n_ab), 1 + np.sqrt(2 / n_ab)])
    own_typ = d["r_own_typ"][..., 0].ravel()
    demo_ok = d["r_demo_ok"].astype(bool)
    demo_typ = d["r_demo_typ"][demo_ok, 0]
    p95 = float(np.percentile(own_typ, 95))
    s["accuracy"] = dict(own_err=med(d["r_own_err"]), own_err_p95=float(np.percentile(d["r_own_err"], 95)),
                         demo_err=med(d["r_demo_err"][demo_ok]),
                         demo_err_p95=float(np.percentile(d["r_demo_err"][demo_ok], 95)),
                         own_noise_cos=med(d["r_own_cos"]))
    s["typicality"] = dict(sampled_noise=med(d["r_samp_typ"][..., 0]), own_inverted=med(own_typ),
                           own_inverted_p95=p95, demo_inverted=med(demo_typ),
                           demo_inverted_p90=float(np.percentile(demo_typ, 90)),
                           demo_over_own=med(demo_typ / np.median(d["r_own_typ"][demo_ok, :, 0], 1)),
                           demo_within_own_p95=float((demo_typ <= p95).mean()),
                           demo_within_prior=float((demo_typ <= s["prior_band"][1]).mean()),
                           demo_full=med(d["r_demo_typ"][demo_ok, 1]), own_full=med(d["r_own_typ"][..., 1]),
                           demo_near=med(d["r_demo_near"][demo_ok]), n_demo=int(demo_ok.sum()),
                           first_action_cos=med(d["r_first_cos"]))
    s["choice_share"] = float(d["r_choice"].mean())
    s["choice_kinds"] = {k: int(((d["r_kind"] == k) & d["r_choice"]).sum()) for k in ("motion", "gripper")}
    # ---- modes
    if len(d.get("m_state", [])):
        Dt, Dn = d["m_D_t"], d["m_D_next"]          # (n, 4, 3): invA, invB, origA, origB ; (n, 12, 3)
        rnd = Dn[:, 4:]
        pair = np.array([np.linalg.norm(r[:, None] - r[None], axis=-1)[np.triu_indices(len(r), 1)] for r in rnd])
        spread, p90 = np.median(pair, 1), np.percentile(pair, 90, axis=1)
        sep_t = np.linalg.norm(Dt[:, 2] - Dt[:, 3], axis=1)
        sep_inv = np.linalg.norm(Dn[:, 0] - Dn[:, 1], axis=1)
        sep_orig = np.linalg.norm(Dn[:, 2] - Dn[:, 3], axis=1)
        cosf = lambda u, v: np.sum(u * v, 1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-9)
        s["modes"] = dict(n=int(len(Dt)), rt_mode_shift_cm=med(np.linalg.norm(Dt[:, :2] - Dt[:, 2:], axis=-1)),
                          rt_err=med(d["m_rt_err"]), sep_t_cm=med(sep_t), zinv_typ=med(d["m_zinv_typ"][..., 0]),
                          zcos_orig=med(d["m_zcos_orig"]),
                          next_sep_inv_cm=med(sep_inv), next_sep_orig_cm=med(sep_orig), next_random_pair_cm=med(spread),
                          next_inv_over_random=med(sep_inv / spread), next_orig_over_random=med(sep_orig / spread),
                          next_inv_beyond_p90=float((sep_inv > p90).mean()),
                          next_orig_beyond_p90=float((sep_orig > p90).mean()),
                          cos_inv_next_vs_t=med(cosf(Dn[:, 0] - Dn[:, 1], Dt[:, 2] - Dt[:, 3])),
                          cos_orig_next_vs_t=med(cosf(Dn[:, 2] - Dn[:, 3], Dt[:, 2] - Dt[:, 3])),
                          same_sign_inv=float((cosf(Dn[:, 0] - Dn[:, 1], Dt[:, 2] - Dt[:, 3]) > 0).mean()),
                          same_sign_orig=float((cosf(Dn[:, 2] - Dn[:, 3], Dt[:, 2] - Dt[:, 3]) > 0).mean()))
    # ---- edits
    names = info["edit_names"]
    dz, da = d["e_dz"].astype(np.float64), d["e_da"].astype(np.float64)     # (n, E, H, 32)
    rows = []
    for e, name in enumerate(names):
        z8, a8 = dz[:, e, :, :8], da[:, e, :, :8]
        en = (z8 ** 2).sum((1, 2))
        same = (z8[..., e] ** 2).sum(1) / en if e < 8 else np.full(len(z8), np.nan)
        cos = (z8 * a8).sum((1, 2)) / (np.linalg.norm(z8.reshape(len(z8), -1), axis=1) *
                                     np.linalg.norm(a8.reshape(len(a8), -1), axis=1) + 1e-12)
        pad = (dz[:, e, :, 8:] ** 2).sum((1, 2)) / (dz[:, e] ** 2).sum((1, 2))
        gain = np.linalg.norm(a8.reshape(len(a8), -1), axis=1) / np.linalg.norm(z8.reshape(len(z8), -1), axis=1)
        # per-dim share of the noise edit (which dims carry it)
        dims = (z8 ** 2).sum(1) / en[:, None]
        rows.append(dict(edit=name, same_dim=med(same), cos_dz_da=med(cos), pad_share=med(pad), gain=med(gain),
                         typ=med(d["e_typ"][:, e, 0]), rt_err=med(d["e_rt_err"][:, e]),
                         dim_shares=np.median(dims, 0).round(3).tolist()))
    s["edits"] = dict(n_states=int(len(dz)), base_typ=med(d["e_base_typ"][:, 0]), rows=rows)
    return s


def figures(out, S, D):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "font.size": 9, "axes.edgecolor": "#9c9c9c"})
    models = list(S)
    fig, axes = plt.subplots(1, len(models), figsize=(5.4 * len(models), 3.6), squeeze=False, sharey=True)
    for c, m in enumerate(models):
        ax, d = axes[0, c], D[m]
        ok = d["r_demo_ok"].astype(bool)
        groups = [("sampled noise", d["r_samp_typ"][..., 0].ravel()),
                  ("own samples, inverted", d["r_own_typ"][..., 0].ravel()),
                  ("logged demo, inverted", d["r_demo_typ"][ok, 0])]
        if len(d.get("m_state", [])):
            groups.append(("mode medoids, inverted", d["m_zinv_typ"][..., 0].ravel()))
        for k, (name, v) in enumerate(groups):
            ax.hist(v, bins=np.linspace(0, 3, 61), histtype="step", lw=2, color=COLORS[k], label=name, density=True)
        lo, hi = S[m]["prior_band"]
        ax.axvspan(lo, hi, color="#e6e6e6", zorder=0)
        ax.set_xlabel("|z|²/n, action block")
        ax.set_title(f"{NAME[m]}: how typical is the inverted noise?", fontsize=9)
    axes[0, 0].set_ylabel("density")
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig_typicality.png", dpi=130)
    plt.close(fig)
    # edits: same-dim share per pushed dim
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    w = 0.8 / len(models)
    for c, m in enumerate(models):
        rows = S[m]["edits"]["rows"]
        joint = [r for r in rows if not r["edit"][0] in "+-"]
        cart = [r for r in rows if r["edit"][0] in "+-"]
        x = np.arange(len(joint))
        axes[0].bar(x + c * w, [r["same_dim"] for r in joint], width=w * 0.9, color=COLORS[c], label=NAME[m])
        axes[0].set_xticks(x + w * (len(models) - 1) / 2, [r["edit"] for r in joint], rotation=30)
        x = np.arange(len(cart))
        axes[1].bar(x + c * w, [r["cos_dz_da"] for r in cart], width=w * 0.9, color=COLORS[c], label=NAME[m])
        axes[1].set_xticks(x + w * (len(models) - 1) / 2, [r["edit"] for r in cart])
    axes[0].axhline(1 / 8, color="#9c9c9c", ls="--", lw=1)
    axes[0].set_ylabel("share of the noise edit on the pushed dim")
    axes[0].set_title("One-dim push, inverted: is it diagonal?", fontsize=9)
    axes[0].legend(fontsize=7, frameon=False)
    axes[1].set_ylabel("cos(noise edit, action edit)")
    axes[1].set_title("Cartesian push (2 cm / 8 steps), inverted", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig_edits.png", dpi=130)
    plt.close(fig)


def report(S):
    f = lambda x, n=2: "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{n}f}"
    ms = list(S)
    md = ["# droid_inversion: flow reversal on pi0.5-DROID and pi0-DROID", "",
          "Open loop on the 184 noise_diversity DROID frames; FlowDAgger inversion; |z|²/n over the action block "
          "(rows 0..H−1, dims 0–7). pi0-LIBERO references: own chunk inverted ≈ 0.62, Astra's corrections 2.9–4.3 "
          "(prompt_steering B), action error 1.18 % (flow_inversion 1a).", "", "## Checks", "",
          "| model | states | OpenPI sampler | env round trip | determinism | first action vs logged (cos) |",
          "|---|---:|---:|---:|---:|---:|"]
    for m in ms:
        c = S[m]["checks"]
        md.append(f"| {NAME[m]} | {S[m]['n_states']} | {f(c['sampler_err'], 4)} | {c['env_roundtrip_err']:.1e} | "
                  f"{c['determinism']} | {f(S[m]['typicality']['first_action_cos'])} |")
    md += ["", "## 1. Accuracy and typicality", "",
           "| | " + " | ".join(NAME[m] for m in ms) + " |", "|---|" + "---:|" * len(ms)]
    rows = [("round-trip action error, own samples (median / p95)",
             lambda s: f"{100 * s['accuracy']['own_err']:.2f} % / {100 * s['accuracy']['own_err_p95']:.2f} %"),
            ("round-trip action error, logged demo (median / p95)",
             lambda s: f"{100 * s['accuracy']['demo_err']:.2f} % / {100 * s['accuracy']['demo_err_p95']:.2f} %"),
            ("cos(inverted, original noise), own samples", lambda s: f(s["accuracy"]["own_noise_cos"])),
            ("prior band (1 ± √(2/n))", lambda s: f"{s['prior_band'][0]:.2f}–{s['prior_band'][1]:.2f}"),
            ("sampled noise", lambda s: f(s["typicality"]["sampled_noise"])),
            ("own samples, inverted (median / p95)",
             lambda s: f"{f(s['typicality']['own_inverted'])} / {f(s['typicality']['own_inverted_p95'])}"),
            ("logged demo, inverted (median / p90)",
             lambda s: f"**{f(s['typicality']['demo_inverted'])}** / {f(s['typicality']['demo_inverted_p90'])}"),
            ("demo / own (same state, median)", lambda s: f(s["typicality"]["demo_over_own"])),
            ("demos within the own-sample p95 / below the prior's upper edge",
             lambda s: f"{f(s['typicality']['demo_within_own_p95'])} / {f(s['typicality']['demo_within_prior'])}"),
            ("all 32 dims: own / demo", lambda s: f"{f(s['typicality']['own_full'])} / {f(s['typicality']['demo_full'])}"),
            ("demo distance to the nearest sample / median sample distance", lambda s: f(s["typicality"]["demo_near"])),
            ("states with a real choice (noise_diversity definition, K=32)",
             lambda s: f"{f(100 * s['choice_share'], 0)} % ({s['choice_kinds']['motion']} motion, "
                       f"{s['choice_kinds']['gripper']} gripper)")]
    for name, fn in rows:
        md.append(f"| {name} | " + " | ".join(fn(S[m]) for m in ms) + " |")
    md += ["", "## 2. Mode selection at choice states", "",
           "Medoid of each mode inverted (z_A, z_B) and decoded again at t and at the logged frame 8 steps later; "
           "compared with the noises that originally produced the two medoids and with 8 random noises there.", "",
           "| | " + " | ".join(NAME[m] for m in ms) + " |", "|---|" + "---:|" * len(ms)]
    mrows = [("choice states with a next frame", "n", 0), ("mode gap at t (cm)", "sep_t_cm", 2),
             ("round trip: shift of the mode's displacement (cm)", "rt_mode_shift_cm", 3),
             ("|z_inv|²/n of the medoids", "zinv_typ", 2), ("cos(z_inv, original noise)", "zcos_orig", 2),
             ("t+8: gap between z_A and z_B, inverted (cm)", "next_sep_inv_cm", 2),
             ("t+8: gap between the original noises (cm)", "next_sep_orig_cm", 2),
             ("t+8: median gap between two random noises (cm)", "next_random_pair_cm", 2),
             ("t+8: inverted gap / random gap", "next_inv_over_random", 2),
             ("t+8: original gap / random gap", "next_orig_over_random", 2),
             ("t+8: inverted gap beyond the random 90th pct", "next_inv_beyond_p90", 2),
             ("t+8: original gap beyond the random 90th pct", "next_orig_beyond_p90", 2),
             ("cos(A−B at t+8, A−B at t), inverted / same sign", ("cos_inv_next_vs_t", "same_sign_inv"), 2),
             ("cos(A−B at t+8, A−B at t), original / same sign", ("cos_orig_next_vs_t", "same_sign_orig"), 2)]
    for name, key, n in mrows:
        cells = []
        for m in ms:
            mo = S[m].get("modes")
            if not mo:
                cells.append("—")
            elif isinstance(key, tuple):
                cells.append(f"{f(mo[key[0]], n)} / {f(mo[key[1]], n)}")
            else:
                cells.append(f(float(mo[key]), n) if key != "n" else str(mo[key]))
        md.append(f"| {name} | " + " | ".join(cells) + " |")
    md += ["", "## 3. Inverted edits (diagonality in joint space)", "",
           "One-dim push: +0.3 internal units on every row. Cartesian push: 2 cm over 8 steps through the pseudo-inverse "
           "of the Panda position Jacobian. same dim = share of the noise edit (action block) on the pushed dim (1/8 = "
           "no preference); cos = cosine between the noise edit and the action edit (1 = same shape); pad = share of the "
           "noise edit in the 24 padding dims; typ = |z|²/n of the edited noise (base: "
           + ", ".join(f"{NAME[m]} {f(S[m]['edits']['base_typ'])}" for m in ms) + ").", "",
           "| edit | " + " | ".join(f"{NAME[m]} same dim | cos | pad | typ | round trip" for m in ms) + " |",
           "|---|" + "---:|---:|---:|---:|---:|" * len(ms)]
    for k, r0 in enumerate(S[ms[0]]["edits"]["rows"]):
        cells = []
        for m in ms:
            r = S[m]["edits"]["rows"][k]
            cells.append(f"{f(r['same_dim'])} | {f(r['cos_dz_da'])} | {f(r['pad_share'])} | {f(r['typ'])} | "
                         f"{f(100 * r['rt_err'], 1)} %")
        md.append(f"| {r0['edit']} | " + " | ".join(cells) + " |")
    md += ["", "Figures: `fig_typicality.png`, `fig_edits.png`."]
    return "\n".join(md)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", action="append", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise SystemExit(f"{out}/summary.json exists; use a new --out")
    S, D = {}, {}
    for spec in a.run:
        name, path = spec.split("=", 1)
        D[name] = load(path)
        S[name] = analyze(D[name])
    figures(out, S, D)
    (out / "summary.json").write_text(json.dumps(dict(models=S, libero_ref=LIBERO_REF), indent=2) + "\n")
    (out / "summary.md").write_text(report(S) + "\n")
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
