#! /usr/bin/env python
"""Do the reversed noises of the six directions share a pattern?

CPU only (numpy, scikit-learn, matplotlib); runs on a laptop.

    python -m rid.analyze_probe runs/probe_v1/probe.npz

Notation, per state s, direction c, strength alpha (one inversion method):
    z_base          the noise that produced the policy's own chunk
    z_c             inverted noise of the prompt action "base + alpha*d_c"
    dz_c = z_c - z_base       the noise *edit* that encodes the direction
Raw z_c is dominated by z_base (a fresh N(0,I) sample per state), so it is
not expected to cluster; dz_c is where a shared pattern would show.

Views written to <out>/ (default: analysis/ next to probe.npz):
 01_pca_raw_z.png        PCA of raw z_c                (the original idea)
 02_pca_dz.png           PCA of dz_c                   (pattern after removing z_base)
 03_tsne_dz.png          t-SNE of dz_c                 (diagnostic only)
 04_readout_xyz.png      dz_c mapped to x/y/z by a linear readout trained on
                         OTHER episodes -> the "understandable space": if a
                         shared pattern exists, held-out points land on the
                         six axis tips
 05_cosine_matrix.png    mean cosine of dz between directions across DIFFERENT
                         states: same pattern => high diagonal, ~-1 for +x/-x
 06_mean_pattern.png     the average dz per direction as an (H x dims) heat map,
                         plus how consistent it is across states
 07_alpha.png            |dz| vs alpha, and cos(dz(a1), dz(a2)) for same state/dir
 08_control.png          did the hand actually move the asked way (per editor)
 summary.md              all numbers
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rid.directions import CANONICAL, NONE, direction_vector  # noqa: E402
from rid.metrics import case_metrics, format_table, summarize  # noqa: E402

COLORS = {"+x": "#d62728", "-x": "#ff9896", "+y": "#2ca02c", "-y": "#98df8a",
          "+z": "#1f77b4", "-z": "#aec7e8"}


def color_of(d):
    return COLORS.get(d, "#7f7f7f")


def load(path):
    d = np.load(path, allow_pickle=False)
    S = {k[2:]: d[k] for k in d.files if k.startswith("s_")}
    C = {k[2:]: d[k] for k in d.files if k.startswith("c_")}
    meta = json.loads(str(d["meta_json"]))
    return S, C, meta


def view(X, dims, env_dim=4):
    """Flatten noise; dims='act' keeps the backend's environment action dims."""
    return (X[:, :, :env_dim] if dims == "act" else X).reshape(len(X), -1)


def noise_delta(S, C, editor, indices, reference="base"):
    """Subtract either sampled base noise or matched unedited inversion noise."""
    states = C["state_idx"][indices].astype(int)
    if reference == "base":
        baseline = S["z_base"][states]
    elif reference == "roundtrip":
        controls = np.flatnonzero((C["editor"] == editor) & (C["direction"] == NONE))
        matched = {}
        for i in controls:
            state = int(C["state_idx"][i])
            if state in matched:
                raise ValueError(f"Duplicate none control for {editor}, state {state}")
            matched[state] = C["z"][i]
        missing = set(states) - matched.keys()
        if missing:
            raise ValueError(f"Missing none controls for {editor}, states {sorted(missing)}")
        baseline = np.stack([matched[s] for s in states])
    else:
        raise ValueError(reference)
    return C["z"][indices] - baseline


def unit_rows(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def scatter_by_dir(ax, P, dirs, alphas, title):
    amax = alphas.max()
    for d in sorted(set(dirs), key=lambda x: (x not in CANONICAL, x)):
        for a in sorted(set(alphas)):
            m = (dirs == d) & (alphas == a)
            ax.scatter(P[m, 0], P[m, 1], s=14 if a == amax else 7, c=color_of(d),
                       marker="o" if a == amax else "^", alpha=0.8,
                       label=f"{d}" if a == amax else None, edgecolors="none")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7, markerscale=1.5, loc="best")


def pairwise_cross_state_cos(U, dirs, states, names):
    """Mean cosine between dz of direction i and dz of direction j, only over
    pairs from DIFFERENT states (so a per-state artefact cannot inflate it)."""
    M = np.full((len(names), len(names)), np.nan)
    G = U @ U.T
    diff_state = states[:, None] != states[None, :]
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            m = (dirs[:, None] == a) & (dirs[None, :] == b) & diff_state
            if m.any():
                M[i, j] = G[m].mean()
    return M


def group_cv_readout(X, Y, groups, alpha_reg=1.0, n_splits=5):
    """Ridge readout X -> Y with leave-episodes-out CV. Returns held-out preds."""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    pred = np.full_like(Y, np.nan, dtype=np.float64)
    k = min(n_splits, len(np.unique(groups)))
    if k < 2:
        return pred
    for tr, te in GroupKFold(n_splits=k).split(X, Y, groups):
        pred[te] = Ridge(alpha=alpha_reg).fit(X[tr], Y[tr]).predict(X[te])
    return pred


def group_cv_probe(X, labels, groups, n_splits=5):
    """Logistic-regression direction classifier, leave-episodes-out accuracy."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    k = min(n_splits, len(np.unique(groups)))
    if k < 2 or len(set(labels)) < 2:
        return np.nan
    correct = 0
    for tr, te in GroupKFold(n_splits=k).split(X, labels, groups):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
        clf.fit(X[tr], labels[tr])
        correct += (clf.predict(X[te]) == labels[te]).sum()
    return correct / len(labels)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("probe", help="probe.npz from rid.probe")
    ap.add_argument("--out", default="")
    ap.add_argument("--method", default="", help="editor to analyse (default: every inv:* editor)")
    ap.add_argument("--dims", default="all", choices=["all", "act"],
                    help="all noise dims, or only environment action dims (from probe metadata)")
    ap.add_argument("--noise-reference", default="base", choices=["base", "roundtrip"],
                    help="base: z_c-z_base; roundtrip: z_c-z_none (matched state and editor)")
    ap.add_argument("--phase", default="", help="restrict to one phase (approach/grasp/carry)")
    ap.add_argument("--tsne_perplexity", type=float, default=30)
    args = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA

    S, C, meta = load(args.probe)
    env_dim = meta.get("env_dim", 4)
    action_scale = meta.get("action_scale", 0.01)
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.probe)), "analysis")
    os.makedirs(out, exist_ok=True)
    H, exec_steps = meta["H"], meta["exec_steps"]
    editors = [e for e in meta["editors"] if e.startswith("inv:")]
    if args.method:
        editors = [args.method]
    md = ["# Noise pattern analysis\n", f"- source: `{args.probe}`",
          f"- task: {meta['task']} / prompt: \"{meta['prompt']}\"",
          f"- states: {len(S['t'])}, H={H}, dims view: `{args.dims}`, "
          f"edit_mode={meta['args']['edit_mode']}, alphas={meta['alphas']}\n"]
    delta_label = "z_c - z_none" if args.noise_reference == "roundtrip" else "z_c - z_base"
    md.append(f"- noise delta: `{delta_label}`; reference={args.noise_reference}\n")

    state_ok = np.ones(len(S["t"]), bool)
    if args.phase:
        state_ok = S["phase"] == args.phase
    md.append("- phases: " + ", ".join(f"{p}={int((S['phase'] == p).sum())}" for p in np.unique(S["phase"])))

    # ---------- control: did the hand move the asked way? ----------
    rows = []
    for i in range(len(C["editor"])):
        si = int(C["state_idx"][i])
        if not state_ok[si]:
            continue
        m = case_metrics(str(C["direction"][i]), float(C["alpha"][i]), C["disp"][i], exec_steps, action_scale)
        z = C["z"][i]
        z_dist = float(np.sqrt(np.mean((z - S["z_base"][si]) ** 2))) if np.isfinite(z).all() else np.nan
        rows.append(dict(editor=str(C["editor"][i]), direction=str(C["direction"][i]), alpha=float(C["alpha"][i]),
                         recon_mse=float(C["recon_mse"][i]), clip_frac=float(C["clip_frac"][i]),
                         latency_ms=float(C["latency_ms"][i]), grip_change=float(C["grip_change"][i]),
                         z_dist=z_dist, success_after=np.nan, **m))
    tab = summarize(rows, ("editor", "alpha"))
    for r in tab:
        r.pop("success_after", None)
    md += ["\n## 1. Control check (displacement vs. base branch, same sim state)\n",
           "hit_rate = moved most along the asked axis; proj/perp in cm; gain = proj / commanded.\n"
           + ("LIBERO OSC target offsets are not a calibrated displacement; gain is undefined.\n"
              if action_scale is None else ""),
           "```", format_table(tab), "```"]
    rt = {}
    for e in editors:
        v = [r for r in rows if r["editor"] == e and r["direction"] == NONE]
        if v:
            rt[e] = float(np.nanmean([r["z_dist"] for r in v]))
    md.append("\nInversion round-trip floor (invert the base chunk itself), rms|z_rt - z_base|: "
              + ", ".join(f"{k}={v:.3f}" for k, v in rt.items()))

    has_disp = np.isfinite(C["disp"]).all(axis=1).any()
    if has_disp:
        eds = sorted({r["editor"] for r in rows})
        fig, axes = plt.subplots(1, len(eds), figsize=(4 * len(eds), 3.6), squeeze=False)
        for ax, e in zip(axes[0], eds):
            for d in CANONICAL:
                v = [r for r in rows if r["editor"] == e and r["direction"] == d]
                if v:
                    ax.scatter([r["alpha"] for r in v], [100 * r["proj"] for r in v], s=8,
                               c=color_of(d), label=d, alpha=0.7)
            a = np.array(sorted({r["alpha"] for r in rows if r["direction"] != NONE}))
            if action_scale is not None:
                ax.plot(a, 100 * a * exec_steps * action_scale, "k--", lw=1, label="commanded")
            ax.set_title(e, fontsize=9)
            ax.set_xlabel("alpha")
            ax.set_ylabel("displacement along asked dir [cm]")
            ax.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "08_control.png"), dpi=130)
        plt.close(fig)

    # ---------- noise geometry, per inversion method ----------
    for e in editors:
        tag = e.replace(":", "_")
        sel = np.array([str(C["editor"][i]) == e and str(C["direction"][i]) != NONE
                        and state_ok[int(C["state_idx"][i])] for i in range(len(C["editor"]))])
        if sel.sum() < 6:
            continue
        si = C["state_idx"][sel].astype(int)
        dirs = C["direction"][sel].astype(str)
        alphas = C["alpha"][sel].astype(float)
        groups = S["episode_seed"][si]
        # Physical state id: z_samples>1 gives several rows per (episode, t);
        # they must count as the SAME state in cross-state comparisons.
        phys = S["episode_seed"][si].astype(np.int64) * 100_000 + S["t"][si].astype(np.int64)
        Z = C["z"][sel]
        DZ = noise_delta(S, C, e, sel, args.noise_reference)
        Xz, Xdz = view(Z, args.dims, env_dim), view(DZ, args.dims, env_dim)
        amax = alphas.max()
        md.append(f"\n## 2. Noise geometry: `{e}`  ({sel.sum()} cases, {len(np.unique(si))} states, "
                  f"{len(np.unique(groups))} episodes)\n")

        # norms
        dz_rms = np.sqrt(np.mean(Xdz ** 2, axis=1))
        md.append("- rms(dz) by alpha: " + ", ".join(
            f"a={a:g}: {dz_rms[alphas == a].mean():.3f}" for a in sorted(set(alphas)))
            + (f"  (round-trip drift {rt[e]:.3f})" if e in rt and args.noise_reference == "base" else ""))
        md.append(f"- |z| > 3 (outside FlowDAgger tanh bound): {100 * np.mean(np.abs(Z) > 3):.2f}% of entries")

        # 01 / 02: PCA raw vs dz
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
        for ax, X, name in ((axes[0], Xz, "raw z_c"), (axes[1], Xdz, f"dz = {delta_label}")):
            pca = PCA(n_components=2).fit(X)
            scatter_by_dir(ax, pca.transform(X), dirs, alphas,
                           f"{e}: PCA of {name}\nexplained var {pca.explained_variance_ratio_.sum():.1%}")
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"01_02_pca_{tag}.png"), dpi=130)
        plt.close(fig)
        pca6 = PCA(n_components=min(6, Xdz.shape[1], len(Xdz))).fit(Xdz)
        md.append("- PCA(dz) explained variance, first 6 PCs: "
                  + ", ".join(f"{v:.1%}" for v in pca6.explained_variance_ratio_))

        # 03: t-SNE (largest alpha only, diagnostic)
        try:
            from sklearn.manifold import TSNE
            m = alphas == amax
            if m.sum() > 10:
                perp = min(args.tsne_perplexity, (m.sum() - 1) / 3)
                P = TSNE(n_components=2, perplexity=perp, init="pca", random_state=0).fit_transform(Xdz[m])
                fig, ax = plt.subplots(figsize=(5, 4.4))
                scatter_by_dir(ax, P, dirs[m], alphas[m], f"{e}: t-SNE of dz (alpha={amax:g})\n"
                               "diagnostic only: distances are not meaningful")
                fig.tight_layout()
                fig.savefig(os.path.join(out, f"03_tsne_{tag}.png"), dpi=130)
                plt.close(fig)
        except Exception as ex:  # noqa: BLE001
            print(f"[t-SNE] skipped: {ex}")

        # 04: readable space = held-out linear readout dz -> alpha * d (x,y,z)
        target = np.stack([a * direction_vector(d) for d, a in zip(dirs, alphas)])
        pred = group_cv_readout(Xdz, target, groups)
        if np.isfinite(pred).all():
            ss_res = ((pred - target) ** 2).sum(0)
            ss_tot = ((target - target.mean(0)) ** 2).sum(0)
            r2 = 1 - ss_res / np.maximum(ss_tot, 1e-12)
            units = np.stack([direction_vector(n) for n in CANONICAL])
            nearest = np.array([CANONICAL[k] for k in np.argmax(pred @ units.T, axis=1)])
            acc = np.mean(nearest[np.isin(dirs, CANONICAL)] == dirs[np.isin(dirs, CANONICAL)])
            md.append("- **held-out linear readout dz -> (x,y,z)**: R2 x/y/z = "
                      + "/".join(f"{v:.2f}" for v in r2) + f", nearest-direction accuracy = {acc:.1%} "
                      "(chance 16.7%). Trained on other episodes, so a high value means the same "
                      "linear pattern encodes the direction in unseen scenes.")
            fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
            for ax, (i, j, nm) in zip(axes, ((0, 1, "x-y"), (0, 2, "x-z"), (1, 2, "y-z"))):
                for d in CANONICAL:
                    for a in sorted(set(alphas)):
                        m = (dirs == d) & (alphas == a)
                        ax.scatter(pred[m, i], pred[m, j], s=12 if a == amax else 6, c=color_of(d),
                                   marker="o" if a == amax else "^", alpha=0.75,
                                   label=d if a == amax else None, edgecolors="none")
                for a in sorted(set(alphas)):
                    for d in CANONICAL:
                        t = a * direction_vector(d)
                        ax.scatter(t[i], t[j], marker="x", c="0.6", s=30, zorder=0)
                ax.axhline(0, c="0.8", lw=0.6)
                ax.axvline(0, c="0.8", lw=0.6)
                ax.set_xlabel("xyz"[i])
                ax.set_ylabel("xyz"[j])
                ax.set_title(f"held-out readout, {nm} plane (x = target)", fontsize=9)
            axes[0].legend(fontsize=7)
            fig.suptitle(f"{e}: dz projected to an interpretable x/y/z space "
                         f"(R2={r2.mean():.2f}, acc={acc:.0%})", fontsize=10)
            fig.tight_layout()
            fig.savefig(os.path.join(out, f"04_readout_xyz_{tag}.png"), dpi=130)
            plt.close(fig)

        # probes: is direction decodable from raw z vs dz, for unseen episodes?
        lab = dirs
        acc_dz = group_cv_probe(Xdz, lab, groups)
        acc_z = group_cv_probe(Xz, lab, groups)
        md.append(f"- logistic probe (leave-episodes-out) direction accuracy: from dz = {acc_dz:.1%}, "
                  f"from raw z = {acc_z:.1%}")

        # 05: cross-state cosine matrix
        names = [d for d in CANONICAL if d in set(dirs)] + sorted(set(dirs) - set(CANONICAL))
        m = alphas == amax
        M = pairwise_cross_state_cos(unit_rows(Xdz[m]), dirs[m], phys[m], names)
        fig, ax = plt.subplots(figsize=(4.8, 4.2))
        im = ax.imshow(M, vmin=-1, vmax=1, cmap="RdBu_r")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names)
        for i in range(len(names)):
            for j in range(len(names)):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title(f"{e}: cos(dz_i(s), dz_j(s')), s != s'\n(alpha={amax:g})", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"05_cosine_{tag}.png"), dpi=130)
        plt.close(fig)
        diag = np.nanmean(np.diag(M))
        opp = [M[names.index(a), names.index(b)] for a, b in (("+x", "-x"), ("+y", "-y"), ("+z", "-z"))
               if a in names and b in names]
        md.append(f"- cross-state cosine of dz (alpha={amax:g}): same direction = {diag:.2f}, "
                  f"opposite pairs (+x/-x, +y/-y, +z/-z) = "
                  + ", ".join(f"{v:.2f}" for v in opp)
                  + ". Same pattern everywhere => diagonal near 1 and opposite pairs near -1; "
                    "near 0 => the edit is state-specific.")
        md.append("\n  cosine matrix:\n```\n" + "      " + " ".join(f"{n:>6}" for n in names) + "\n"
                  + "\n".join(f"{a:>5} " + " ".join(f"{M[i, j]:6.2f}" for j in range(len(names)))
                              for i, a in enumerate(names)) + "\n```")

        # 06: mean pattern per direction, (H x dims) heat maps + consistency
        show_dims = env_dim if args.dims == "act" else DZ.shape[-1]
        fig, axes = plt.subplots(2, len(names), figsize=(2.3 * len(names), 5.2), squeeze=False)
        vmax = np.percentile(np.abs(DZ[m][:, :, :show_dims]), 99)
        for k, d in enumerate(names):
            md_ = (dirs == d) & m
            mean = DZ[md_][:, :, :show_dims].mean(0)
            snr = np.abs(mean) / (DZ[md_][:, :, :show_dims].std(0) + 1e-9)
            axes[0, k].imshow(mean.T, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            axes[0, k].set_title(f"{d}: mean dz", fontsize=8)
            axes[1, k].imshow(snr.T, aspect="auto", cmap="viridis", vmin=0, vmax=3)
            axes[1, k].set_title(f"{d}: |mean|/std", fontsize=8)
            for r in (0, 1):
                axes[r, k].set_xlabel("chunk step")
                axes[r, k].set_ylabel("noise dim" if k == 0 else "")
        fig.suptitle(f"{e}: average noise edit per direction (alpha={amax:g}). "
                     "Bottom: consistency across states (>1 = shared)", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"06_mean_pattern_{tag}.png"), dpi=130)
        plt.close(fig)
        dim_energy = (DZ[m] ** 2).mean(axis=(0, 1))
        md.append(f"- share of dz energy in env dims 0..{env_dim - 1}: "
                  f"{dim_energy[:env_dim].sum() / dim_energy.sum():.1%} "
                  f"(per dim: " + ", ".join(f"{v / dim_energy.sum():.1%}" for v in dim_energy[:env_dim]) + ")")

        # 07: alpha behaviour
        al = sorted(set(alphas))
        if len(al) >= 2:
            a1, a2 = al[0], al[-1]
            cos12 = []
            for s in np.unique(si):
                for d in names:
                    i1 = np.where((si == s) & (dirs == d) & (alphas == a1))[0]
                    i2 = np.where((si == s) & (dirs == d) & (alphas == a2))[0]
                    if len(i1) and len(i2):
                        u, v = Xdz[i1[0]], Xdz[i2[0]]
                        cos12.append(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))
            fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
            for d in names:
                axes[0].plot(al, [dz_rms[(dirs == d) & (alphas == a)].mean() for a in al], "o-",
                             c=color_of(d), label=d)
            if e in rt and args.noise_reference == "base":
                axes[0].axhline(rt[e], c="k", ls=":", label="round-trip floor")
            axes[0].set_xlabel("alpha")
            axes[0].set_ylabel("rms(dz)")
            axes[0].legend(fontsize=7)
            axes[1].hist(cos12, bins=20, color="0.4")
            axes[1].set_xlabel(f"cos(dz(alpha={a1:g}), dz(alpha={a2:g})), same state & dir")
            fig.tight_layout()
            fig.savefig(os.path.join(out, f"07_alpha_{tag}.png"), dpi=130)
            plt.close(fig)
            md.append(f"- same state & direction, cos(dz at alpha={a1:g}, dz at alpha={a2:g}) "
                      f"median = {np.median(cos12):.2f} (near 1 => strength just scales one pattern)")

    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nwrote figures + summary.md to {out}")


if __name__ == "__main__":
    main()
