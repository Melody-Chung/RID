"""row_profile analysis: is the per-row noise gain set by pi0's uncertainty, and does it explain the
inverted templates' time profile?

H1  gain ~ spread:   g[h,d] (action change per unit noise push) tracks sigma[h,d] (std over noise
                     samples). Flow matching with a narrow conditional action distribution gives
                     a ~ mean + sigma * z per coordinate, so g / sigma should be ~constant.
H2  templates = offset / gain:  the inverted dz[h,d] at a state is predicted, with NO fitted
                     parameter, by (env offset[h] * a_int[d]) / g[h,d] at that state; with one
                     constant per dim by offset * a_int / sigma. A constant-over-rows prediction
                     (Flow Control / naive style) is the baseline the profile has to beat.
Also: linearity in the push size, cross-dim coupling (off-diagonal gain), temporal locality of a
single-row push, and how the profile changes along the episode. NumPy (+ Matplotlib).
"""

import argparse
import json
from pathlib import Path

import numpy as np

from rid.directions import NONE

DIMS = ("x", "y", "z", "rx", "ry", "rz", "grip")
ENV_DIM = 7
MIN_SIGMA = 1e-4
MIN_GAIN = 1e-3


def load(path):
    with np.load(path, allow_pickle=False) as a:
        data = {k: a[k] for k in a.files if k != "meta_json"}
        meta = json.loads(str(a["meta_json"]))
    return data, meta


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or a[ok].std() == 0 or b[ok].std() == 0:
        return np.nan
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def r2(y, pred):
    y, pred = np.asarray(y, float).ravel(), np.asarray(pred, float).ravel()
    ok = np.isfinite(y) & np.isfinite(pred)
    if ok.sum() < 3:
        return np.nan
    ss = np.sum((y[ok] - y[ok].mean()) ** 2)
    return float(1 - np.sum((y[ok] - pred[ok]) ** 2) / ss) if ss > 0 else np.nan


def fit_scale(y, x):
    """Least-squares c in y ~ c * x (through the origin)."""
    y, x = np.asarray(y, float).ravel(), np.asarray(x, float).ravel()
    ok = np.isfinite(y) & np.isfinite(x)
    den = np.sum(x[ok] ** 2)
    return float(np.sum(x[ok] * y[ok]) / den) if den > 0 else np.nan


def early_late(profile, k):
    """mean |rows 0..k-1| / mean |rows k..H-1|; >1 means the executed rows are larger."""
    p = np.abs(np.asarray(profile, float))
    return float(np.nanmean(p[:k]) / np.nanmean(p[k:])) if np.nanmean(p[k:]) > 0 else np.nan


def diag_gain(col_resp):
    """(S, E, d_push, H, d) -> (S, E, H, d): response of action dim d to its own noise dim."""
    return np.stack([col_resp[:, :, d, :, d] for d in range(ENV_DIM)], axis=-1)


def h1_gain_vs_spread(gain, sigma, k):
    rows = []
    for d in range(ENV_DIM):
        g, s = gain[..., d], sigma[..., d]
        ok = (s > MIN_SIGMA) & (np.abs(g) > MIN_GAIN)
        per_state = [pearson(g[i], s[i]) for i in range(len(g))]
        ratio = np.where(ok, g / np.where(ok, s, 1), np.nan)
        slope = np.polyfit(np.log(s[ok]), np.log(np.abs(g[ok])), 1)[0] if ok.sum() > 3 else np.nan
        rows.append(dict(dim=DIMS[d], valid=float(ok.mean()),
                         corr_over_rows=float(np.nanmean(per_state)) if np.isfinite(per_state).any() else None,
                         loglog_slope=float(slope) if np.isfinite(slope) else None,
                         gain_over_sigma_median=float(np.nanmedian(ratio)) if np.isfinite(ratio).any() else None,
                         gain_over_sigma_cv_rows=float(np.nanmean(np.nanstd(ratio, axis=1)
                                                                  / np.abs(np.nanmean(ratio, axis=1))))
                         if np.isfinite(ratio).any() else None,
                         sigma_early_late=early_late(np.nanmean(s, axis=0), k),
                         gain_early_late=early_late(np.nanmean(g, axis=0), k),
                         need_early_late=early_late(np.nanmean(1 / np.where(np.abs(g) > MIN_GAIN, g, np.nan),
                                                               axis=0), k)))
    return rows


def match_probe(data, probe_path, method, hand_tol=5e-3):
    """Map gain states onto probe states with the same (episode seed, t), identical z_base and the hand
    within hand_tol m (the probe restores the simulator after its branches, which is not bit-exact)."""
    p, pmeta = load(probe_path)
    index = {(int(e), int(t)): i for i, (e, t) in enumerate(zip(p["s_episode_seed"], p["s_t"]))}
    pairs = []
    for i, (e, t) in enumerate(zip(data["episode_seed"], data["t"])):
        j = index.get((int(e), int(t)))
        if j is not None and np.allclose(p["s_z_base"][j][:, :ENV_DIM], data["z_base"][i][:, :ENV_DIM], atol=1e-6) \
                and np.max(np.abs(p["s_hand"][j] - data["hand"][i])) <= hand_tol:
            pairs.append((i, j))
    hand = [float(np.max(np.abs(p["s_hand"][j] - data["hand"][i]))) for i, j in pairs]
    return p, pmeta, pairs, hand


def h2_templates(data, gain, sigma, probe, pairs, method, k):
    """Per probe case: dz[h, d] (own dim) vs offset * a_int / gain (0 params), / sigma (1 per dim),
    and a constant over rows (1 per dim)."""
    c = probe
    none = {int(c["c_state_idx"][r]): c["c_z"][r] for r in
            np.flatnonzero((c["c_editor"] == method) & (c["c_direction"] == NONE))}
    by_dim = {d: dict(y=[], g=[], s=[], one=[], prof_y=[], prof_g=[]) for d in range(ENV_DIM)}
    for i, j in pairs:
        for r in np.flatnonzero((c["c_editor"] == method) & (c["c_state_idx"] == j) & (c["c_direction"] != NONE)):
            direction = str(c["c_direction"][r])
            axis = direction[1:]
            if axis not in ("x", "y", "z", "rx", "ry", "rz", "g") or j not in none:
                continue
            d = DIMS.index("grip" if axis == "g" else axis)
            offset = (c["c_ref"][r][:, d] - c["s_base_env"][j][:, d]).astype(float)
            if np.max(np.abs(offset)) < 1e-6:
                continue                                      # no-op edit (e.g. -g with an open gripper)
            dz = (c["c_z"][r] - none[j])[:, d].astype(float)
            need = offset * float(data["a_int"][i][d])
            g = np.where(np.abs(gain[i, :, d]) > MIN_GAIN, gain[i, :, d], np.nan)
            s = np.where(sigma[i, :, d] > MIN_SIGMA, sigma[i, :, d], np.nan)
            b = by_dim[d]
            b["y"].append(dz)
            b["g"].append(need / g)
            b["s"].append(need / s)
            b["one"].append(need)
            b["prof_y"].append(dz * np.sign(need.mean()))
            b["prof_g"].append(need / g * np.sign(need.mean()))
    rows = []
    for d, b in by_dim.items():
        if not b["y"]:
            continue
        y, pg, ps, one = (np.stack(b[key]) for key in ("y", "g", "s", "one"))
        cs, c1 = fit_scale(y, ps), fit_scale(y, one)
        rows.append(dict(dim=DIMS[d], cases=len(y),
                         r2_gain_zero_param=r2(y, pg), slope_gain=fit_scale(y, pg),
                         r2_sigma_one_param=r2(y, cs * ps), r2_constant_one_param=r2(y, c1 * one),
                         profile_corr_gain=pearson(np.nanmean(b["prof_y"], axis=0), np.nanmean(b["prof_g"], axis=0)),
                         dz_early_late=early_late(np.nanmean(b["prof_y"], axis=0), k),
                         pred_early_late=early_late(np.nanmean(b["prof_g"], axis=0), k),
                         mean_profile_dz=np.nanmean(b["prof_y"], axis=0).tolist(),
                         mean_profile_pred=np.nanmean(b["prof_g"], axis=0).tolist()))
    return rows


def cross_gain(col_resp, eref, k):
    """7x7: mean change of action dim d' (executed rows) per unit push of noise dim d, / own-dim gain."""
    m = col_resp[:, eref, :, :k, :].mean(axis=(0, 2))           # (d_push, d')
    own = np.diag(m)
    return (m / np.where(np.abs(own) > MIN_GAIN, own, np.nan)[:, None]).tolist(), m.tolist()


def locality(row_resp, rows):
    """For a push on row r: share of the own-dim response that lands on row r, and the profile."""
    out = []
    for ri, r in enumerate(rows):
        prof = np.mean(np.abs(np.stack([row_resp[:, ri, d, :, d] for d in range(6)], -1)), axis=(0, 2))
        total = prof.sum()
        out.append(dict(row=r, share_on_row=float(prof[r] / total) if total > 0 else None,
                        share_within_2=float(prof[max(0, r - 2):r + 3].sum() / total) if total > 0 else None,
                        profile=prof.tolist()))
    return out


def analyze(gain_path, out, probe=None, method="inv:flowdagger", exec_rows=10, plots=True):
    data, meta = load(gain_path)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    eps = np.asarray(meta["eps"], float)
    eref = int(np.argmin(np.abs(eps - 1.0)))
    k = int(exec_rows)
    gain_all = diag_gain(data["col_resp"])                       # (S, E, H, 7)
    gain, sigma = gain_all[:, eref], data["sigma"]
    h1 = h1_gain_vs_spread(gain, sigma, k)
    linear = [dict(dim=DIMS[d], **{f"eps_{e:g}": float(np.nanmean(gain_all[:, i, :, d]) / np.nanmean(gain[:, :, d]))
                                   for i, e in enumerate(eps)}) for d in range(ENV_DIM)]
    cross_rel, cross_abs = cross_gain(data["col_resp"], eref, k)
    local = locality(data["row_resp"], meta["rows"])
    t = data["t"]
    phases = []
    for lo, hi in ((0, 40), (40, 80), (80, 10 ** 6)):
        mask = (t >= lo) & (t < hi)
        if mask.any():
            phases.append(dict(t=f"{lo}-{hi if hi < 10 ** 6 else ''}", states=int(mask.sum()),
                               sigma_early_late={DIMS[d]: early_late(sigma[mask, :, d].mean(0), k) for d in range(6)},
                               gain_early_late={DIMS[d]: early_late(gain[mask, :, d].mean(0), k) for d in range(6)}))
    h2, matched, hand = [], 0, []
    if probe:
        p, pmeta, pairs, hand = match_probe(data, probe, method)
        matched = len(pairs)
        if pairs:
            h2 = h2_templates(data, gain, sigma, p, pairs, method, k)
    report = dict(gain=str(gain_path), task=meta["task"], states=int(len(t)), H=meta["H"], exec_rows=k,
                  eps_ref=float(eps[eref]), probe=str(probe) if probe else None, matched_states=matched,
                  matched_hand_diff_m=dict(median=float(np.median(hand)), max=float(np.max(hand))) if hand else None,
                  h1=h1, h2=[{kk: v for kk, v in r.items() if not kk.startswith("mean_profile")} for r in h2],
                  linearity=linear, cross_gain_relative=cross_rel, cross_gain=cross_abs,
                  locality=[{kk: v for kk, v in r.items() if kk != "profile"} for r in local], phases=phases)
    (out / "row_profile.json").write_text(json.dumps(report, indent=2, default=lambda x: None) + "\n")
    f = lambda v, fmt=".3f": "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else format(v, fmt)
    md = ["# row_profile: per-row noise gain vs pi0's uncertainty", "",
          f"- Gain data: `{gain_path}`; task `{meta['task']}`; {len(t)} states, t in {sorted(set(t.tolist()))}",
          f"- Internal (normalized) action space, dims 0-6. Gain g[h,d] = central difference of action dim d per "
          f"unit push of noise dim d on all rows (eps={eps[eref]:g}); sigma[h,d] = std over "
          f"{meta['args']['samples']} noise samples. Early = rows 0-{k - 1} (executed), late = rows {k}-{meta['H'] - 1}.",
          "", "## H1. Does the gain track the spread?", "",
          "Proportional (g = c·sigma) means: corr over rows ~1, log-log slope ~1, small row-to-row CV of g/sigma. "
          "`need` = 1/g = noise required per unit action change.", "",
          "| Dim | corr(g, sigma) over rows | log-log slope | median g/sigma | CV of g/sigma over rows | "
          "sigma early/late | g early/late | need early/late |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in h1:
        md.append(f"| {r['dim']} | {f(r['corr_over_rows'])} | {f(r['loglog_slope'], '.2f')} | "
                  f"{f(r['gain_over_sigma_median'], '.2f')} | {f(r['gain_over_sigma_cv_rows'], '.2f')} | "
                  f"{f(r['sigma_early_late'], '.2f')} | {f(r['gain_early_late'], '.2f')} | "
                  f"{f(r['need_early_late'], '.2f')} |")
    md += ["", "## H2. Do gain / spread predict the inverted templates?", ""]
    if not probe:
        md.append("No `--probe` given; skipped.")
    elif not h2:
        md.append(f"No gain state matched a probe state ({matched} matches). Run the collector with the probe's "
                  "seeds and `--advance-steps` equal to the probe's advance (10 for direction_templates).")
    else:
        md += [f"{matched}/{len(t)} states matched the probe (`{probe}`) by episode seed, t, z_base and hand position "
               f"(hand difference median {np.median(hand) * 1000:.2f} mm, max {np.max(hand) * 1000:.2f} mm). "
               f"dz = z_dir − z_none (own dim) from {method}. Predictions: offset·a_int / g (no fitted parameter), "
               "offset·a_int / (c·sigma) (one c per dim), and c·offset·a_int, i.e. the same push on every row "
               "(one c per dim; Flow Control / naive style).", "",
               "| Dim | cases | R² gain (0 params) | slope | R² sigma (1 param) | R² constant (1 param) | "
               "profile corr | dz early/late | predicted early/late |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in h2:
            md.append(f"| {r['dim']} | {r['cases']} | {f(r['r2_gain_zero_param'])} | {f(r['slope_gain'], '.2f')} | "
                      f"{f(r['r2_sigma_one_param'])} | {f(r['r2_constant_one_param'])} | {f(r['profile_corr_gain'])} | "
                      f"{f(r['dz_early_late'], '.2f')} | {f(r['pred_early_late'], '.2f')} |")
    md += ["", "## Linearity (mean gain at each push size / gain at the reference size)", "",
           "| Dim | " + " | ".join(f"eps={e:g}" for e in eps) + " |", "|---|" + "---:|" * len(eps)]
    for r in linear:
        md.append(f"| {r['dim']} | " + " | ".join(f(r[f'eps_{e:g}'], '.2f') for e in eps) + " |")
    md += ["", "## Cross-dim coupling (executed rows; action change of column dim per unit push of row's noise "
           "dim, relative to the own-dim gain)", "",
           "| push \\ response | " + " | ".join(DIMS) + " |", "|---|" + "---:|" * ENV_DIM]
    for d, row in enumerate(cross_rel):
        md.append(f"| {DIMS[d]} | " + " | ".join(f(v, '+.2f') for v in row) + " |")
    md += ["", "## Temporal locality of a single-row push (translation + rotation dims)", "",
           "| pushed row | share of response on that row | within ±2 rows |", "|---:|---:|---:|"]
    for r in local:
        md.append(f"| {r['row']} | {f(r['share_on_row'], '.1%')} | {f(r['share_within_2'], '.1%')} |")
    if phases:
        md += ["", "## Along the episode (sigma early/late, gain early/late; translation + rotation dims)", "",
               "| t | states | " + " | ".join(f"sigma {d}" for d in DIMS[:6]) + " | "
               + " | ".join(f"g {d}" for d in DIMS[:6]) + " |", "|---|---:|" + "---:|" * 12]
        for ph in phases:
            md.append(f"| {ph['t']} | {ph['states']} | "
                      + " | ".join(f(ph['sigma_early_late'][d], '.2f') for d in DIMS[:6]) + " | "
                      + " | ".join(f(ph['gain_early_late'][d], '.2f') for d in DIMS[:6]) + " |")
    md += ["", "## Reading", "",
           "- H1 holds if g/sigma is nearly constant over rows (corr and log-log slope near 1). Then the noise "
           "needed per row can be read off pi0's own sample spread: no inversion and no displacement calibration.",
           "- H2: if the 0-parameter gain prediction (and the 1-parameter sigma prediction) has clearly higher R² "
           "than the constant-over-rows prediction, the templates' time profile IS the gain profile, and a "
           "mapper Δz[h,d] = k·v_d·a_int[d]/g[h,d] (or ∝ 1/sigma) should match the inverted templates.",
           "- `need early/late` > 1: executed rows need more noise than later rows, as seen in the template_transfer templates.",
           "- Cross-dim coupling: off-diagonal entries are the coupling a 7x7 mapper has to compensate.",
           "- Locality near 100% on the pushed row: rows can be steered independently (segment commands)."]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    if plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 4, figsize=(17, 7.5))
        h = np.arange(meta["H"])
        norm = lambda v: v / np.nanmean(np.abs(v))
        prof = {r["dim"]: r for r in h2}
        for d, ax in enumerate(axes.ravel()[:ENV_DIM]):
            ax.plot(h, norm(np.nanmean(sigma[:, :, d], 0)), label="sigma")
            ax.plot(h, norm(np.nanmean(gain[:, :, d], 0)), label="gain g")
            ax.plot(h, norm(1 / np.nanmean(np.where(np.abs(gain[:, :, d]) > MIN_GAIN, gain[:, :, d], np.nan), 0)),
                    label="need 1/g")
            if DIMS[d] in prof:
                ax.plot(h, norm(np.asarray(prof[DIMS[d]]["mean_profile_dz"])), "k", lw=2, label="inverted dz")
                ax.plot(h, norm(np.asarray(prof[DIMS[d]]["mean_profile_pred"])), "k--", label="pred offset/g")
            ax.axvspan(0, k - 1, color="grey", alpha=.15)
            ax.set_title(DIMS[d])
            ax.set_xlabel("chunk row")
        axes[0, 0].legend(fontsize=8)
        axes.ravel()[-1].axis("off")
        fig.suptitle("Per-row profiles, each normalized to mean 1 (grey = executed rows)")
        fig.tight_layout()
        fig.savefig(out / "01_profiles.png", dpi=140)
        plt.close(fig)
    print("\n".join(md))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gain")
    parser.add_argument("--out", required=True)
    parser.add_argument("--probe", default=None, help="direction_templates probe.npz with matching states (same seeds, advance)")
    parser.add_argument("--method", default="inv:flowdagger")
    parser.add_argument("--exec-rows", type=int, default=10)
    parser.add_argument("--no-plots", action="store_true")
    cli = parser.parse_args()
    analyze(cli.gain, cli.out, cli.probe, cli.method, cli.exec_rows, plots=not cli.no_plots)
