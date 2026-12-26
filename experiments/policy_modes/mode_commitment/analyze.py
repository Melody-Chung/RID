"""mode_commitment analysis (CPU): H1-H5 statistics and figures F1-F7.

Usage: CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu python -m experiments.policy_modes.mode_commitment.analyze --split dev
Reads runs/policy_modes/mode_commitment/<model>/<split>/s*.npz|json; writes results/policy_modes/mode_commitment/summary_<split>.json, figs/F*_<split>.png|pdf.
Pre-registered (JOURNAL 01:40): flip rate = share of base samples flipped with alpha <= 4 sigma_k; k* per state = first k
with chi(k) < 0.1 at eps = 0.25; the model-level k* is the median over dev multimodal states (frozen from dev for test).
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from experiments.policy_modes.mode_commitment.common import MODELS, R_EXEC, ROOT, boot_ci, cv_auc, load_states

NAMES = {"pi05_droid": "pi0.5-DROID", "pi0_droid": "pi0-DROID", "pi0_libero": "pi0-LIBERO"}
COL = {"pi05_droid": "#00b894", "pi0_droid": "#f47230", "pi0_libero": "#257de0"}
ARMC = {"T probe@k": "#257de0", "C1 z-push (k=0)": "#6a4ce2", "C2 random@k": "#999999", "C3 mean-diff@k": "#00b894",
        "C4 best-of-N": "#f2a600", "C5 action residual": "#ec4647", "C6 renoise+reject@k": "#ee7fac"}
INK, INK2 = "#191919", "#666666"
A_BUDGET = 4.0
K = 10
RUNS = [str(ROOT / "runs/policy_modes/mode_commitment")]


def load(model, split, root):
    out = []
    for f in sorted(glob.glob(f"{root}/{model}/{split}/s*.json")):
        m = json.load(open(f))
        out.append((m, f.replace(".json", ".npz")))
    return out


# ------------------------------------------------------------------ E1
def e1_state(npz, rng):
    a = np.load(npz)
    xe, lab = a["xe"].astype(np.float64), a["lab"].astype(int)
    N = len(lab)
    r = dict(auc=[cv_auc(xe[k], lab) for k in range(K + 1)])
    perm = rng.permutation(lab)
    r["shuf"] = [cv_auc(xe[k], perm) for k in (0, 5, 10)]
    R = rng.standard_normal((xe.shape[-1], 70)) / np.sqrt(70)
    r["rp70"] = [cv_auc(xe[k] @ R, lab) for k in range(K + 1)]
    nscal = {}
    for n in (32, 128, 512):
        v = []
        for rep in range(5 if n < N else 1):
            sub = rng.choice(N, n, replace=False) if n < N else np.arange(N)
            if min(lab[sub].sum(), n - lab[sub].sum()) >= 3:
                v.append(cv_auc(xe[0][sub], lab[sub], folds=min(5, int(min(lab[sub].sum(), n - lab[sub].sum())))))
        nscal[n] = float(np.nanmean(v)) if v else float("nan")
    r["nscal"] = nscal
    # noise_diversity style: nearest centroid, 4-fold, first 32 samples, accuracy vs majority
    l32, z32 = lab[:32], xe[0][:32]
    hits = 0
    idx = rng.permutation(32)
    for f in range(4):
        te, tr = idx[f::4], np.setdiff1d(idx, idx[f::4])
        if l32[tr].min() == l32[tr].max():
            hits += int((l32[te] == l32[tr][0]).sum())
            continue
        mu = np.stack([z32[tr][l32[tr] == c].mean(0) for c in (0, 1)])
        hits += int((np.argmin(((z32[te][:, None] - mu[None]) ** 2).sum(-1), 1) == l32[te]).sum())
    r["nc32"], r["maj32"] = hits / 32, max(l32.mean(), 1 - l32.mean())
    # separation in normalized action units (executed block) for H3
    xK = xe[K]
    m0, m1 = xK[lab == 0].mean(0), xK[lab == 1].mean(0)
    u = (m1 - m0) / (np.linalg.norm(m1 - m0) + 1e-12)
    r["delta"] = float(np.linalg.norm(m1 - m0))
    r["s_within"] = float(np.sqrt(np.mean([((xK[lab == c] - (m0, m1)[c]) @ u).var() for c in (0, 1)])))
    # where the k=0 probe weight sits: share of |w|^2 per action dim (summed over rows) and on rows 0-7
    from experiments.policy_modes.mode_commitment.common import logreg, standardize_fit
    U = xe.shape[-1] // R_EXEC
    mu, sd = standardize_fit(xe[0])
    w, _ = logreg((xe[0] - mu) / sd, lab.astype(float))
    W = (w.reshape(R_EXEC, U) ** 2)
    r["w0_dim_share"] = (W.sum(0) / W.sum()).tolist()
    r["w0_rows07_share"] = float(W[:8].sum() / W.sum())
    # AUC-based commitment: first k with CV AUC >= 0.9
    ok = [k for k in range(K + 1) if np.isfinite(r["auc"][k]) and r["auc"][k] >= 0.9]
    r["k_auc90"] = ok[0] if ok else np.nan
    return r


def tau_pred(delta, s=0.0):
    """Speciation tau*: tau*delta/2 = sqrt((1-tau)^2 + tau^2 s^2); s = 0 gives 2/(2+delta)."""
    tau = np.linspace(0, 1, 2001)
    f = tau * delta / 2 - np.sqrt((1 - tau) ** 2 + (tau * s) ** 2)
    i = np.flatnonzero(f >= 0)
    return float(tau[i[0]]) if len(i) else 1.0


# ------------------------------------------------------------------ E2
def e2_state(npz, eps=0.25):
    a = np.load(npz)
    if "chi" not in a.files:
        return None
    ei = int(np.argmin(np.abs(a["chi_eps"] - eps)))
    chi = a["chi"][ei].mean(-1)                       # (K,)
    allc = {float(e): a["chi"][i].mean(-1).tolist() for i, e in enumerate(a["chi_eps"])}
    below = np.flatnonzero(chi < 0.1)
    kstar = int(below[0]) if len(below) else K
    sl = -np.diff(chi)
    mean_sl = (chi[0] - chi[-1]) / (K - 1)
    knee = float(sl.max() / mean_sl) if mean_sl > 1e-3 else np.nan
    return dict(chi=chi.tolist(), chi_all=allc, kstar=kstar, knee=knee)


# ------------------------------------------------------------------ E3 / E4
def e3_state(npz, kstar_model):
    a = np.load(npz)
    if "S_success" not in a.files:
        return None
    al = a["alphas"]
    bud = al <= A_BUDGET
    S, mp, im, jr = a["S_success"], a["S_maha_push"], a["S_in_mode"], a["S_jerk"]   # (nb, 3, K, na)
    nb = S.shape[0]
    first = np.where(S.any(-1), S.argmax(-1), -1)                                      # (nb, 3, K)
    pick = lambda M: np.where(first >= 0, np.take_along_axis(M, np.maximum(first, 0)[..., None], -1)[..., 0], np.nan)
    r = dict(flip_budget=S[..., bud].any(-1).mean(0), flip_any=S.any(-1).mean(0),               # (3, K)
             min_alpha=np.nanmedian(np.where(first >= 0, al[np.maximum(first, 0)], np.nan), 0),
             maha_push=np.nanmedian(pick(mp), 0), in_mode=np.nanmedian(pick(im), 0), jerk=np.nanmedian(pick(jr), 0),
             probe_acc=a["S_probe_acc_held"], cos_pm=a["S_cos_probe_md"])
    C6 = a["C6_success"]                                                                   # (nb, K, 16)
    f6 = np.where(C6.any(-1), C6.argmax(-1), -1)
    r["c6_flip"] = C6.any(-1).mean(0)
    r["c6_in_mode"] = np.nanmedian(np.where(f6 >= 0, np.take_along_axis(a["C6_in_mode"], np.maximum(f6, 0)[..., None], -1)[..., 0], np.nan), 0)
    r["c6_jerk"] = np.nanmedian(np.where(f6 >= 0, np.take_along_axis(a["C6_jerk"], np.maximum(f6, 0)[..., None], -1)[..., 0], np.nan), 0)
    r["c6_tries"] = np.nanmedian(np.where(f6 >= 0, f6 + 1.0, np.nan), 0)
    r["c5_flip"], r["c5_in_mode"], r["c5_jerk"] = float(a["C5_success"].mean()), float(np.nanmedian(a["C5_in_mode"])), \
        float(np.nanmedian(a["C5_jerk"]))
    lab = a["lab"]
    p_t = np.array([(lab == t).mean() for t in 1 - a["src"]])
    r["p_t"] = p_t
    # E4 success vs NFE per base
    ks = int(kstar_model)
    budgets = np.array([10, 20, 40, 80, 160, 320, 400, 480, 640])
    E4 = a["E4_success"][0]                                                                # (nb, K, na)
    f4 = np.where(E4[:, ks].any(-1), E4[:, ks].argmax(-1), -1)
    nfe_ctms = np.where(f4 >= 0, 320 + ks + (K - ks) * (f4 + 1), np.inf)
    fa = first[:, 0, ks]
    nfe_amort = np.where(fa >= 0, ks + (K - ks) * (fa + 1), np.inf)
    r["e4"] = dict(budgets=budgets, ctms=(nfe_ctms[:, None] <= budgets[None]).astype(float),
                   amort=(nfe_amort[:, None] <= budgets[None]).astype(float),
                   bon=1 - (1 - p_t[:, None]) ** (budgets[None] // 10), p_t=p_t,
                   disc_ok=np.array([min(a["E4_nB_disc"]) >= 2] * nb))
    r["nb"] = nb
    return r


# ------------------------------------------------------------------ figures
def style(ax, title):
    ax.set_title(title, loc="left", fontsize=9.5, color=INK)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(color="#eeeeee")
    ax.set_axisbelow(True)


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=150, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")


def med_ci(rows, f):
    return np.array([boot_ci([f(r, k) for r in rows]) for k in range(K + 1)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="dev")
    p.add_argument("--root", default=str(ROOT / "runs/policy_modes/mode_commitment"))
    p.add_argument("--out", default=str(ROOT / "results/policy_modes/mode_commitment"))
    p.add_argument("--kstar-from", default="", help="summary json to take the frozen k* from (test split)")
    p.add_argument("--tag", default="")
    a = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    RUNS[0] = a.root
    out = Path(a.out)
    figs = out / "figs"
    figs.mkdir(parents=True, exist_ok=True)
    tag = a.split + a.tag
    rng = np.random.default_rng(0)
    frozen = json.load(open(a.kstar_from))["kstar_model"] if a.kstar_from else (
        json.load(open(out / "summary_dev.json"))["kstar_model"] if a.split == "test" and (out / "summary_dev.json").exists() else {})
    summ = dict(split=a.split, models={}, kstar_model={}, frozen_from_dev=bool(frozen))
    data = {}
    for model in MODELS:
        recs = load(model, a.split, a.root)
        if not recs:
            continue
        print(f"[an] {model} {len(recs)} states", flush=True)
        D = dict(meta=[m for m, _ in recs], e1={}, e2={}, e3={})
        for m, f in recs:
            s = m["state"]
            if m["choice"] or m["rare"] or m["ctrl"]:
                D["e1"][s] = e1_state(f, rng)
            e2 = e2_state(f)
            if e2:
                D["e2"][s] = e2
        multi = [m["state"] for m in D["meta"] if m["choice"]]
        rare = [m["state"] for m in D["meta"] if m["rare"]]
        ctrl = [m["state"] for m in D["meta"] if m["ctrl"]]
        ks = [D["e2"][s]["kstar"] for s in multi if s in D["e2"]]
        kmodel = frozen.get(model, int(np.median(ks)) if ks else 5)
        summ["kstar_model"][model] = int(kmodel)
        for m, f in recs:
            if m["choice"] or m["rare"]:
                e3 = e3_state(f, kmodel)
                if e3:
                    D["e3"][m["state"]] = e3
        data[model] = D
        # -------- statistics
        S = dict(n_states=len(recs), n_choice=len(multi), n_rare=len(rare), n_ctrl=len(ctrl),
                 share_choice=len(multi) / len(recs), share_rare=len(rare) / len(recs))
        san = [m for m in D["meta"] if "det_max" in m]
        S["sanity"] = dict(n=len(san), det_max=max([m["det_max"] for m in san], default=None),
                           ref_max=max([m["ref_max"] for m in san], default=None),
                           to_env_max=max([m["to_env_max"] for m in san], default=None))
        for grp, ids in (("choice", multi), ("rare", rare), ("ctrl", ctrl)):
            e1 = [D["e1"][s] for s in ids if s in D["e1"]]
            if not e1:
                continue
            G = dict(n=len(e1))
            G["auc_k"] = [boot_ci([r["auc"][k] for r in e1]) for k in range(K + 1)]
            G["rp70_k"] = [boot_ci([r["rp70"][k] for r in e1]) for k in range(K + 1)]
            G["shuf_0_5_10"] = [boot_ci([r["shuf"][j] for r in e1]) for j in range(3)]
            G["auc0_vs_N"] = {n: boot_ci([r["nscal"][n] for r in e1]) for n in (32, 128, 512)}
            G["nc32_acc"], G["nc32_maj"] = boot_ci([r["nc32"] for r in e1]), boot_ci([r["maj32"] for r in e1])
            G["w0_dim_share"] = np.median(np.array([r["w0_dim_share"] for r in e1]), 0).tolist()
            G["w0_rows07_share"] = boot_ci([r["w0_rows07_share"] for r in e1])
            G["H1_kill"] = bool(all(G["auc_k"][k][0] < 0.8 for k in range(9)))
            G["k_auc90"] = boot_ci([r["k_auc90"] for r in e1])
            e2 = [D["e2"][s] for s in ids if s in D["e2"]]
            if e2:
                G["chi_k"] = [boot_ci([r["chi"][k] for r in e2]) for k in range(K)]
                for e in (0.1, 0.25, 0.5):
                    v = [r["chi_all"][e] for r in e2 if e in r["chi_all"]]
                    if v:
                        G[f"chi_k_eps{e}"] = np.median(np.array(v), 0).tolist()
                G["kstar"] = boot_ci([r["kstar"] for r in e2])
                G["knee"] = boot_ci([r["knee"] for r in e2])
                G["H2_kill"] = bool(G["knee"][0] < 2)
                pairs = [(D["e2"][s]["kstar"], D["e1"][s]["delta"], D["e1"][s]["s_within"]) for s in ids
                         if s in D["e2"] and s in D["e1"]]
                if len(pairs) >= 5:
                    from scipy.stats import spearmanr
                    kk, dd, ss = map(np.array, zip(*pairs))
                    rho, pv = spearmanr(kk, dd)
                    ka = np.array([D["e1"][s]["k_auc90"] for s in ids if s in D["e2"] and s in D["e1"]], float)
                    okm = np.isfinite(ka)
                    rho2 = spearmanr(ka[okm], dd[okm])[0] if okm.sum() >= 5 else np.nan
                    G["H3"] = dict(rho=float(rho), p=float(pv), rho_kauc=float(rho2), n=len(pairs),
                                   kstar_pred_median=float(np.median([K * tau_pred(d) for d in dd])),
                                   kstar_pred_s_median=float(np.median([K * tau_pred(d, s) for d, s in zip(dd, ss)])),
                                   delta_median=float(np.median(dd)), kill=bool(rho > -0.2))
            S[grp] = G
        e3 = [D["e3"][s] for s in multi + rare if s in D["e3"]]
        if e3:
            arms = ("probe", "random", "meandiff")
            E = dict(n_states=len(e3), kstar=int(kmodel))
            for ai, arm in enumerate(arms):
                E[arm] = {key: [boot_ci([float(r[key][ai, k]) for r in e3]) for k in range(K)]
                          for key in ("flip_budget", "flip_any", "min_alpha", "maha_push", "in_mode", "jerk")}
            E["c6"] = {key: [boot_ci([float(r[key][k]) for r in e3]) for k in range(1, K)]
                       for key in ("c6_flip", "c6_in_mode", "c6_jerk", "c6_tries")}
            E["c5"] = {key: boot_ci([r[key] for r in e3]) for key in ("c5_flip", "c5_in_mode", "c5_jerk")}
            E["probe_acc_held"] = [boot_ci([float(r["probe_acc"][k]) for r in e3]) for k in range(K)]
            E["cos_probe_meandiff"] = [boot_ci([float(r["cos_pm"][k]) for r in e3]) for k in range(K)]
            fb = np.array([E["probe"]["flip_budget"][k][0] for k in range(K)])
            ma = np.array([E["probe"]["maha_push"][k][0] for k in range(K)])
            E["H4"] = dict(flip_at_kstar=float(fb[kmodel]), flip_at_0=float(fb[0]), maha_at_kstar=float(ma[kmodel]),
                           maha_at_0=float(ma[0]), kill=bool(fb[kmodel] < 0.6 or not any(
                               fb[k] >= fb[0] - 0.05 and ma[k] < ma[0] for k in range(1, K))))
            # E4 / H5 pooled over (state, base)
            bins = [(0, .05), (.05, .10), (.10, .20), (.20, 1.01)]
            E4 = {}
            pt = np.concatenate([r["e4"]["p_t"] for r in e3])
            for lo, hi in bins:
                sel = (pt >= lo) & (pt < hi)
                if sel.sum() == 0:
                    continue
                g = lambda key: np.concatenate([r["e4"][key] for r in e3])[sel].mean(0).tolist()
                E4[f"{lo:.2f}-{hi:.2f}"] = dict(n=int(sel.sum()), budgets=e3[0]["e4"]["budgets"].tolist(),
                                                ctms=g("ctms"), amort=g("amort"), bon=g("bon"))
            E["E4"] = E4
            E["H5_kill"] = bool(all(all(b >= c for b, c in zip(v["bon"], v["ctms"])) for v in E4.values())) if E4 else None
            S["e3"] = E
        summ["models"][model] = S
    json.dump(summ, open(out / f"summary_{tag}.json", "w"), indent=1, default=float)
    print(f"[an] wrote summary_{tag}.json", flush=True)
    make_figures(data, summ, figs, tag, plt, a.split)
    print("[an] ANALYZE DONE", flush=True)


def make_figures(data, summ, figs, tag, plt, split):
    models = [m for m in MODELS if m in summ["models"]]
    ks = np.arange(K + 1)
    # ---------------- F1 readability
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw=dict(width_ratios=[2.2, 1]))
    for m in models:
        G = summ["models"][m].get("choice")
        if not G:
            continue
        v = np.array(G["auc_k"])
        ax[0].plot(ks, v[:, 0], "-o", color=COL[m], lw=2, ms=4, label=f"{NAMES[m]} (n={G['n']} multimodal states)")
        ax[0].fill_between(ks, v[:, 1], v[:, 2], color=COL[m], alpha=0.15, lw=0)
        r = np.array(G["rp70_k"])
        ax[0].plot(ks, r[:, 0], ":", color=COL[m], lw=1.2)
        sh = G["shuf_0_5_10"]
        ax[0].plot([0, 5, 10], [s[0] for s in sh], "x", color=COL[m], ms=6)
        C = summ["models"][m].get("ctrl")
        if C:
            ax[0].plot(ks, np.array(C["auc_k"])[:, 0], "--", color=COL[m], lw=1, alpha=0.6)
    ax[0].axhline(0.8, color=INK2, lw=0.8, ls="--")
    ax[0].text(0.1, 0.81, "H1 threshold 0.8", fontsize=7.5, color=INK2)
    ax[0].axhline(0.5, color="#bbbbbb", lw=0.8)
    ax[0].set_xlabel("Euler steps done k  (k=0: noise z,  k=10: final action = ceiling)")
    ax[0].set_ylabel("held-out AUC of linear probe x_k → final mode")
    ax[0].set_xticks(ks)
    ax[0].set_ylim(0.4, 1.02)
    ax[0].legend(frameon=False, fontsize=7.5, loc="lower right",
                 title="solid: probe (median, 95% CI)   dotted: random 70-d projection\n"
                       "dashed: unimodal control (2-means cut)   x: shuffled labels", title_fontsize=7)
    style(ax[0], f"F1  Is the final mode linearly readable from x_k?  ({split})")
    for m in models:
        G = summ["models"][m].get("choice")
        if not G:
            continue
        ns = [32, 128, 512]
        v = np.array([G["auc0_vs_N"][n] for n in ns])
        ax[1].errorbar(ns, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=COL[m], marker="o", lw=2,
                       capsize=3, label=NAMES[m])
    ax[1].set_xscale("log", base=2)
    ax[1].set_xticks([32, 128, 512], ["32", "128", "512"])
    ax[1].axhline(0.5, color="#bbbbbb", lw=0.8)
    ax[1].set_xlabel("samples per state N")
    ax[1].set_ylabel("AUC at k = 0 (noise z)")
    ax[1].legend(frameon=False, fontsize=7.5)
    style(ax[1], "H1'  AUC at k=0 vs sample size")
    save(fig, figs, f"F1_readability_auc_vs_k_{tag}")
    plt.close(fig)
    # ---------------- F2 flip susceptibility
    fig, ax = plt.subplots(1, len(models), figsize=(4.3 * len(models), 3.8), squeeze=False)
    for i, m in enumerate(models):
        a_ = ax[0, i]
        for grp, ls, lab_ in (("choice", "-", "multimodal"), ("rare", "-.", "rare mode"), ("ctrl", "--", "unimodal control")):
            G = summ["models"][m].get(grp)
            if not G or "chi_k" not in G:
                continue
            v = np.array(G["chi_k"])
            a_.plot(range(K), v[:, 0], ls, color=COL[m] if grp != "ctrl" else INK2, lw=2, marker="o", ms=3,
                    label=f"{lab_} (n={G['n']})")
            if grp != "ctrl":
                a_.fill_between(range(K), v[:, 1], v[:, 2], color=COL[m], alpha=0.12, lw=0)
            if grp == "choice":
                for e, al in ((0.1, 0.45), (0.5, 0.45)):
                    if f"chi_k_eps{e}" in G:
                        a_.plot(range(K), G[f"chi_k_eps{e}"], ":", color=COL[m], alpha=0.8, lw=1)
        a_.axhline(0.1, color=INK2, lw=0.8, ls="--")
        ksm = summ["kstar_model"][m]
        a_.axvline(ksm, color=INK, lw=1)
        a_.text(ksm + 0.1, a_.get_ylim()[1] * 0.92, f"k*={ksm}", fontsize=8)
        a_.set_xlabel("perturbation step k")
        a_.set_ylabel("χ(k) = P(mode flips)")
        a_.set_xticks(range(K))
        a_.legend(frameon=False, fontsize=7.5, title="ε=0.25σ_k (dotted: ε=0.1, 0.5)", title_fontsize=7)
        style(a_, f"F2  {NAMES[m]}: flip susceptibility")
    save(fig, figs, f"F2_flip_susceptibility_{tag}")
    plt.close(fig)
    # ---------------- F3 k* vs separation
    fig, ax = plt.subplots(1, len(models), figsize=(4.3 * len(models), 3.8), squeeze=False)
    dg = np.linspace(0.05, 12, 200)
    for i, m in enumerate(models):
        a_ = ax[0, i]
        D = data[m]
        ids = [mm["state"] for mm in D["meta"] if mm["choice"] and mm["state"] in D["e2"] and mm["state"] in D["e1"]]
        x = np.array([D["e1"][s]["delta"] for s in ids])
        y = np.array([D["e2"][s]["kstar"] for s in ids]) + rng_jit(len(ids))
        y2 = np.array([D["e1"][s]["k_auc90"] for s in ids], float)
        a_.scatter(x, y, s=22, color=COL[m], alpha=0.8, label="k* (χ < 0.1)", zorder=3)
        a_.scatter(x, y2, s=18, facecolors="none", edgecolors=INK2, label="first k with AUC ≥ 0.9", zorder=2)
        a_.plot(dg, [K * tau_pred(d) for d in dg], color=INK, lw=1.2, label="τ* = 2/(2+Δ) (×K)")
        H3 = summ["models"][m].get("choice", {}).get("H3")
        a_.set_xscale("log")
        a_.set_xlabel("Δ = mode separation, normalized action units (executed block)")
        a_.set_ylabel("commitment step k")
        a_.set_ylim(-0.5, 10.5)
        a_.legend(frameon=False, fontsize=7.5)
        style(a_, f"F3  {NAMES[m]}" + (f": Spearman ρ={H3['rho']:+.2f} (n={H3['n']})" if H3 else ""))
    save(fig, figs, f"F3_kstar_vs_separation_{tag}")
    plt.close(fig)
    # ---------------- F4 steering cost vs k (models with E3)
    em = [m for m in models if "e3" in summ["models"][m]]
    if not em:
        return
    fig, ax = plt.subplots(2, len(em), figsize=(4.6 * len(em), 6.6), squeeze=False)
    for i, m in enumerate(em):
        E = summ["models"][m]["e3"]
        for arm, nm in (("probe", "T probe@k"), ("random", "C2 random@k"), ("meandiff", "C3 mean-diff@k")):
            v = np.array(E[arm]["flip_budget"])
            ax[0, i].plot(range(K), v[:, 0], "-o", ms=3, lw=2, color=ARMC[nm], label=nm)
            ax[0, i].fill_between(range(K), v[:, 1], v[:, 2], color=ARMC[nm], alpha=0.12, lw=0)
            c = np.array(E[arm]["min_alpha"])
            ax[1, i].plot(range(K), c[:, 0], "-o", ms=3, lw=2, color=ARMC[nm], label=nm)
        v = np.array(E["c6"]["c6_flip"])
        ax[0, i].plot(range(1, K), v[:, 0], "-s", ms=3, lw=1.5, color=ARMC["C6 renoise+reject@k"], label="C6 renoise+reject@k (≤16 tries)")
        for r_ in range(2):
            ax[r_, i].axvline(E["kstar"], color=INK, lw=1)
            ax[r_, i].set_xticks(range(K))
            ax[r_, i].set_xlabel("injection step k (k=0 = push the noise z, arm C1)")
        ax[0, i].set_ylabel(f"flip rate (push ≤ {A_BUDGET:g} σ_k)")
        ax[0, i].set_ylim(-0.02, 1.02)
        ax[1, i].set_ylabel("median minimal push α (σ_k units)")
        ax[1, i].set_yscale("log")
        ax[0, i].legend(frameon=False, fontsize=7.5)
        style(ax[0, i], f"F4  {NAMES[m]} (n={E['n_states']} states): flip rate")
        style(ax[1, i], "push cost of the successful flips")
    save(fig, figs, f"F4_steering_cost_vs_k_{tag}")
    plt.close(fig)
    # ---------------- F5 pareto
    fig, ax = plt.subplots(1, len(em), figsize=(5.2 * len(em), 4.4), squeeze=False)
    for i, m in enumerate(em):
        E, a_ = summ["models"][m]["e3"], ax[0, i]
        ksm = E["kstar"]
        pts = []
        for arm, nm in (("probe", "T probe@k"), ("random", "C2 random@k"), ("meandiff", "C3 mean-diff@k")):
            fl = np.array(E[arm]["flip_budget"])[:, 0]
            om = np.array(E[arm]["in_mode"])[:, 0]
            if arm == "probe":
                a_.plot(om, fl, "-", color=ARMC[nm], lw=1, alpha=0.5)
                for k in range(K):
                    a_.annotate(str(k), (om[k], fl[k]), fontsize=6.5, color=ARMC[nm], xytext=(3, 2), textcoords="offset points")
                pts.append(("C1 z-push (k=0)", om[0], fl[0]))
            pts.append((nm if arm != "probe" else f"T probe@k*={ksm}", om[ksm], fl[ksm]))
        c6f, c6m = np.array(E["c6"]["c6_flip"])[:, 0], np.array(E["c6"]["c6_in_mode"])[:, 0]
        pts.append(("C6 renoise+reject@k", c6m[ksm - 1] if ksm >= 1 else c6m[0], c6f[ksm - 1] if ksm >= 1 else c6f[0]))
        pts.append(("C5 action residual", E["c5"]["c5_in_mode"][0], E["c5"]["c5_flip"][0]))
        pts.append(("C4 best-of-N", 1.0, float(np.mean([b["bon"][-1] for b in E["E4"].values()])) if E["E4"] else np.nan))
        for nm, x, y in pts:
            key = "T probe@k" if nm.startswith("T probe") else nm
            a_.scatter([x], [y], s=60, color=ARMC[key], edgecolors="white", linewidths=1.5, zorder=4, label=nm)
        a_.axvline(1.0, color="#bbbbbb", lw=0.8)
        a_.set_xscale("log")
        from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
        a_.xaxis.set_major_locator(FixedLocator([1, 1.25, 1.5, 2, 3, 4]))
        a_.xaxis.set_minor_locator(NullLocator())
        a_.xaxis.set_minor_formatter(NullFormatter())
        a_.set_xticklabels(["1", "1.25", "1.5", "2", "3", "4"])
        a_.set_xlabel("output OOD cost (Mahalanobis to target mode / natural; 1 = natural)")
        a_.set_ylabel(f"flip success (push ≤ {A_BUDGET:g} σ_k; C4: N ≤ 64; C6: ≤ 16 tries)")
        a_.set_ylim(-0.02, 1.05)
        a_.legend(frameon=False, fontsize=7, loc="lower right")
        style(a_, f"F5  {NAMES[m]}: flip success vs OOD cost")
    save(fig, figs, f"F5_pareto_flip_vs_ood_{tag}")
    plt.close(fig)
    # ---------------- F6 success vs NFE by p_B
    for m in em:
        E4 = summ["models"][m]["e3"]["E4"]
        if not E4:
            continue
        fig, ax = plt.subplots(1, len(E4), figsize=(3.6 * len(E4), 3.4), squeeze=False)
        for i, (bn, v) in enumerate(E4.items()):
            a_ = ax[0, i]
            b = v["budgets"]
            a_.plot(b, v["bon"], "-o", ms=3, lw=2, color=ARMC["C4 best-of-N"], label="C4 best-of-N")
            a_.plot(b, v["ctms"], "-o", ms=3, lw=2, color=ARMC["T probe@k"], label="CTMS (N0=32 discovery)")
            a_.plot(b, v["amort"], "--", lw=1.5, color=ARMC["T probe@k"], label="CTMS, probe amortized (no discovery)")
            a_.set_xscale("log")
            a_.set_ylim(-0.02, 1.02)
            a_.set_xlabel("network evaluations (NFE)")
            if i == 0:
                a_.set_ylabel("P(output in target mode)")
                a_.legend(frameon=False, fontsize=7)
            lo, hi = bn.split("-")
            style(a_, f"p_B {float(lo):.0%}–{min(float(hi), 1):.0%} (n={v['n']})")
        fig.suptitle(f"F6  {NAMES[m]}: success vs NFE by target-mode probability (k*={summ['models'][m]['e3']['kstar']})",
                     x=0.01, ha="left", fontsize=10)
        fig.tight_layout()
        save(fig, figs, f"F6_success_vs_nfe_by_pB_{m}_{tag}")
        if m == "pi05_droid":
            save(fig, figs, f"F6_success_vs_nfe_by_pB_{tag}")
        plt.close(fig)
    # ---------------- F7 examples (primary model)
    m = "pi05_droid" if "pi05_droid" in em else em[0]
    examples(data[m], summ["models"][m], m, figs, tag, plt, split)


def rng_jit(n):
    return np.random.default_rng(1).uniform(-0.15, 0.15, n)


def hand_path(E, st, data):
    """env actions (n, rows, dims) -> cumulative hand positions (n, 9, 3) cm over 8 steps."""
    from experiments.policy_modes.mode_commitment.common import Displacer
    if data == "droid":
        from rid.droid_data import fk
        cal = json.load(open(ROOT / "runs/policy_modes/noise_diversity/finetuned/calib.json"))
        v = np.clip(E[:, :8, :7], -1, 1)
        q = st["q0"][None, None] + np.cumsum(v * np.asarray(cal["jv_scale"]), axis=1)
        q = np.concatenate([np.repeat(st["q0"][None, None], len(E), 0), q], 1)
        return (fk(q, cal["fk_tool"]) - fk(st["q0"], cal["fk_tool"])) * 100
    d = Displacer("libero")
    return np.array([[[0, 0, 0]] + [[d.mapper.predicted_motion(e[:t])[ax] for ax in "xyz"] for t in range(1, 9)] for e in E])


def examples(D, S, m, figs, tag, plt, split):
    data = MODELS[m][2]
    ksm = S["e3"]["kstar"]
    cand = []
    for s, r in D["e3"].items():
        cand.append((r["flip_budget"][0, ksm], s))
    cand = [s for _, s in sorted(cand, reverse=True)[:3]]
    if not cand:
        return
    states = load_states(data)
    fig, ax = plt.subplots(1, len(cand), figsize=(4.4 * len(cand), 4.0), squeeze=False)
    for i, s in enumerate(cand):
        a = np.load(f"{RUNS[0]}/{m}/{split}/s{s:03d}.npz")
        lab, env = a["lab"], a["env"].astype(np.float32)
        P = hand_path(env[:200], states[s], data)
        l2 = lab[:200]
        a_ = ax[0, i]
        # project on the two axes of largest spread of the endpoints
        end = P[:, -1]
        c = end - end.mean(0)
        V = np.linalg.svd(c, full_matrices=False)[2][:2]
        for c_, col, nm in ((0, "#257de0", "mode A (majority)"), (1, "#f47230", "mode B (minority)")):
            sel = np.flatnonzero(l2 == c_)[:40]
            for j, t in enumerate(sel):
                q = P[t] @ V.T
                a_.plot(q[:, 0], q[:, 1], color=col, alpha=0.25, lw=0.8, label=nm if j == 0 else None)
        if "S_env_probe" in a.files:
            S_ = a["S_success"][:, 0, ksm]
            bases, src = a["bases"], a["src"]
            shown = 0
            for bi in range(len(bases)):
                if src[bi] != 0 or not S_[bi].any():
                    continue
                li = int(S_[bi].argmax())
                eo = a["S_env_probe"][bi, ksm, li].astype(np.float32)[None]
                po = hand_path(eo, states[s], data)[0] @ V.T
                pb = hand_path(env[bases[bi]][None], states[s], data)[0] @ V.T
                a_.plot(pb[:, 0], pb[:, 1], "--", color=INK, lw=1.4, label="base sample (mode A)" if shown == 0 else None)
                a_.plot(po[:, 0], po[:, 1], "-", color="#00b894", lw=2.2,
                        label=f"CTMS output (push at k*={ksm})" if shown == 0 else None)
                shown += 1
                if shown >= 2:
                    break
        meta = [mm for mm in D["meta"] if mm["state"] == s][0]
        a_.set_xlabel("hand displacement along endpoint PC1 (cm)")
        a_.set_ylabel("along endpoint PC2 (cm)")
        a_.legend(frameon=False, fontsize=7)
        style(a_, f"F7  state {s} ({meta['kind']}, p_B={meta['p_B']:.2f}, gap {meta['gap']:.1f} cm)")
    save(fig, figs, f"F7_examples_{tag}")
    plt.close(fig)


if __name__ == "__main__":
    main()
