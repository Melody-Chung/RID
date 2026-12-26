"""mode_commitment R6 (CPU, no new decoding): are the gripper "modes" temporal? i.e. mode 1 = switch the gripper now, mode 2 =
switch it a few steps later, with the same arm motion around the switch.

    python -m experiments.policy_modes.mode_commitment.gripper_timing --out runs/policy_modes/mode_commitment/r6_gripper_timing

Data: pi0-LIBERO, jacobian states (32 samples, full 50-step chunks, env actions; gripper -1 open / +1 close);
pi0.5-DROID, noise_diversity frames (64 samples, 15-step chunks; gripper position 0 open / 1 closed).
Gripper-split state (jacobian / noise_diversity definition): the sign of the mean gripper command over the first 8 steps splits the
samples with a minority >= 20 %. "now" = the samples whose first-8-step gripper differs from the current gripper,
"later" = the others. tau = first chunk step whose gripper command differs from the current gripper (inf = never in
the chunk).
"""

import argparse
import json
from pathlib import Path

import numpy as np

H8 = 8


def tau_of(G, cur_closed, thr):
    """G (K, H) gripper commands -> first step with the other state, H+? -> np.inf."""
    other = (G > thr) if not cur_closed else (G <= thr)
    t = np.where(other.any(1), other.argmax(1), np.inf)
    return t.astype(float)


def aligned_profile(M, tau, before=4, after=8):
    """M (K, H, 3) translation actions; mean profile around each sample's switch step (NaN outside the chunk)."""
    K, H, _ = M.shape
    out = np.full((K, before + after, 3), np.nan)
    for k in range(K):
        if not np.isfinite(tau[k]):
            continue
        t = int(tau[k])
        for j, s in enumerate(range(t - before, t + after)):
            if 0 <= s < H:
                out[k, j] = M[k, s]
    return out


def analyze(name, items, H, thr):
    rows = []
    for it in items:
        G, M, cur = it["G"], it["M"], it["cur_closed"]
        sw8 = ((G[:, :H8] > thr).mean(1) > 0.5) if not cur else ((G[:, :H8] <= thr).mean(1) > 0.5)
        share_now = sw8.mean()
        if not (0.2 <= share_now <= 0.8):
            continue
        tau = tau_of(G, cur, thr)
        now, later = sw8, ~sw8
        t_now, t_late = tau[now], tau[later]
        fin_late = np.isfinite(t_late)
        # arm motion: unaligned (same chunk step) vs aligned at the switch
        un = np.abs(M[now, :16].mean(0) - M[later, :16].mean(0)).mean()
        pa, pb = aligned_profile(M[now], t_now), aligned_profile(M[later], t_late)
        al = np.nanmean(np.abs(np.nanmean(pa, 0) - np.nanmean(pb, 0))) if fin_late.sum() >= 3 else np.nan
        # pre-switch motion of "later": does the arm keep moving (approach) before it switches?
        pre_later = np.linalg.norm(M[later, :H8].mean(0), axis=1).mean()
        pre_now = np.linalg.norm(M[now, :H8].mean(0), axis=1).mean()
        rows.append(dict(state=it["id"], kind="close" if not cur else "open", share_now=float(share_now),
                         tau_now=float(np.median(t_now)), tau_later=float(np.median(t_late)) if fin_late.any() else None,
                         later_switch_in_chunk=float(fin_late.mean()), dtau=(float(np.median(t_late[fin_late]) - np.median(t_now))
                                                                           if fin_late.any() else None),
                         arm_diff_unaligned=float(un), arm_diff_aligned=float(al) if np.isfinite(al) else None,
                         arm_speed_now=float(pre_now), arm_speed_later=float(pre_later),
                         tau_later_all=t_late.tolist(), tau_now_all=t_now.tolist()))
    return rows


def load_libero(root):
    items = []
    for tdir in sorted(Path(root).glob("libero_90_*")):
        by = {}
        for line in open(tdir / "states.jsonl"):
            s = json.loads(line)
            by.setdefault((s["driver"], s["seed"]), []).append(s)
        for (drv, seed), sts in by.items():
            f = tdir / f"{drv}_ep{seed}.npz"
            if not f.exists():
                continue
            A = np.load(f)["actions"]
            for i, s in enumerate(sts[:len(A)]):
                cur = (s["last_grip"] or -1) > 0
                items.append(dict(id=f"{tdir.name}/{drv}{seed}/t{s['t']}", G=A[i, :, :, 6], M=A[i, :, :, :3], cur_closed=cur))
    return items


def load_droid(npz, frames):
    a = np.load(npz)
    F = np.load(frames)
    items = []
    for i in range(len(a["act_env"])):
        E = a["act_env"][i]
        items.append(dict(id=f"droid_s{i}", G=E[:, :, 7], M=E[:, :, :3], cur_closed=bool(F["gripper"][i][0] > 0.5)))
    return items


def summarize(rows, H):
    if not rows:
        return dict(n=0)
    lat = np.array([r["later_switch_in_chunk"] for r in rows])
    dt = [r["dtau"] for r in rows if r["dtau"] is not None]
    un = [r["arm_diff_unaligned"] for r in rows if r["arm_diff_aligned"] is not None]
    al = [r["arm_diff_aligned"] for r in rows if r["arm_diff_aligned"] is not None]
    return dict(n=len(rows), close=sum(r["kind"] == "close" for r in rows), open=sum(r["kind"] == "open" for r in rows),
                tau_now_median=float(np.median([r["tau_now"] for r in rows])),
                later_switch_in_chunk_median=float(np.median(lat)),
                states_most_later_switch=float(np.mean(lat >= 0.8)), states_later_never=float(np.mean(lat <= 0.2)),
                dtau_median=float(np.median(dt)) if dt else None, dtau_iqr=[float(x) for x in np.percentile(dt, [25, 75])] if dt else None,
                arm_unaligned_median=float(np.median(un)) if un else None, arm_aligned_median=float(np.median(al)) if al else None,
                aligned_better=float(np.mean(np.array(al) < np.array(un))) if al else None, n_aligned=len(al),
                **_timing(rows, H))


def _timing(rows, H):
    gaps, rng90 = [], []
    for r in rows:
        t = np.array(r["tau_now_all"] + r["tau_later_all"])
        t = np.where(np.isfinite(t), t, H + 1)
        u = np.unique(t)
        gaps.append(np.diff(u).max() if len(u) > 1 else 0)
        rng90.append(np.percentile(t, 90) - np.percentile(t, 10))
    return dict(tau_gap_median=float(np.median(gaps)), states_tau_gap_ge4=int((np.array(gaps) >= 4).sum()),
                tau_p10_p90_median=float(np.median(rng90)),
                arm_speed_now_median=float(np.median([r["arm_speed_now"] for r in rows])),
                arm_speed_later_median=float(np.median([r["arm_speed_later"] for r in rows])))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    res["pi0-LIBERO"] = analyze("pi0-LIBERO", load_libero("runs/noise_action_map/jacobian/collect"), 50, 0.0)
    res["pi0.5-DROID"] = analyze("pi0.5-DROID", load_droid("runs/policy_modes/noise_diversity/finetuned/pi05_droid.npz", "runs/policy_modes/noise_diversity/finetuned/frames.npz"), 15, 0.5)
    S = {k: summarize(v, 50 if "LIBERO" in k else 15) for k, v in res.items()}
    md = ["# mode_commitment R6: are the gripper modes the same switch at a different time?", "",
          "Gripper-split states: the first-8-step gripper command splits the samples (minority >= 20 %). 'now' = samples that "
          "switch the gripper within the first 8 steps, 'later' = the others. tau = first chunk step whose command is the "
          "other gripper state. Arm motion = translation actions (env units; LIBERO dims x y z, DROID first 3 joint velocities).", "",
          "| model | states (close / open) | tau of 'now' (median step) | 'later' samples that switch inside the chunk (median share) "
          "| states where >= 80 % of 'later' switch in the chunk | states where <= 20 % do | delay later - now (median, IQR) "
          "| arm difference, same step / aligned at the switch | aligned smaller |",
          "|---|---|---:|---:|---:|---:|---|---|---:|"]
    for k, s in S.items():
        if not s["n"]:
            md.append(f"| {k} | 0 | | | | | | | |")
            continue
        H = 50 if "LIBERO" in k else 15
        md.append(f"| {k} (chunk {H}) | {s['n']} ({s['close']} / {s['open']}) | {s['tau_now_median']:.0f} | "
                  f"{s['later_switch_in_chunk_median']:.0%} | {s['states_most_later_switch']:.0%} | {s['states_later_never']:.0%} | "
                  f"{s['dtau_median']} ({s['dtau_iqr']}) | {s['arm_unaligned_median']:.3f} / {s['arm_aligned_median']} (n={s['n_aligned']}) | "
                  f"{s['aligned_better']} |")
    md += ["", "Is the switch time bimodal or a continuum cut at the 8-step threshold?", ""]
    for k, s_ in S.items():
        if s_["n"]:
            md.append(f"- {k}: largest empty stretch between switch times in a state, median {s_['tau_gap_median']:.0f} step(s) "
                      f"({s_['states_tau_gap_ge4']} of {s_['n']} states have a gap >= 4 steps); p10-p90 range of switch times "
                      f"{s_['tau_p10_p90_median']:.0f} steps; arm speed over the first 8 steps 'now' {s_['arm_speed_now_median']:.3f} vs "
                      f"'later' {s_['arm_speed_later_median']:.3f} (env units)")
    md += ["", "## Per state", "", "| model | state | kind | share now | tau now | tau later | later switch in chunk | delay | arm same step | arm aligned |",
           "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k, rows in res.items():
        for r in rows:
            f = lambda v, fmt: "-" if v is None else fmt.format(v)
            md.append(f"| {k} | {r['state']} | {r['kind']} | {r['share_now']:.2f} | {r['tau_now']:.0f} | {f(r['tau_later'], '{:.0f}')} | "
                      f"{r['later_switch_in_chunk']:.2f} | {f(r['dtau'], '{:.0f}')} | {r['arm_diff_unaligned']:.3f} | "
                      f"{f(r['arm_diff_aligned'], '{:.3f}')} |")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    json.dump(dict(summary=S, states=res), open(out / "summary.json", "w"), indent=1)
    figure(out / "fig_tau.png", res)
    print("\n".join(md[:8 + len(S)]))


def figure(path, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, len(res), figsize=(6.5 * len(res), 4))
    for A, (k, rows) in zip(np.atleast_1d(ax), res.items()):
        H = 50 if "LIBERO" in k else 15
        for j, r in enumerate(sorted(rows, key=lambda r: r["tau_now"])):
            tn = np.array(r["tau_now_all"]); tl = np.array(r["tau_later_all"])
            A.scatter(tn, np.full(len(tn), j) + np.random.default_rng(j).uniform(-0.25, 0.25, len(tn)), s=6, color="#257de0")
            tl_f = np.where(np.isfinite(tl), tl, H + 1)
            A.scatter(tl_f, np.full(len(tl), j) + np.random.default_rng(j + 99).uniform(-0.25, 0.25, len(tl)), s=6,
                      color="#f47230")
        A.axvline(H8 - 0.5, color="k", ls="--", lw=0.8)
        A.axvline(H + 0.5, color="#999999", lw=0.8)
        A.set_xlabel(f"step at which the gripper switches (>{H}: not in this chunk)")
        A.set_ylabel("gripper-split state")
        A.set_title(f"{k}: blue = 'now' samples, orange = 'later' samples", fontsize=9, loc="left")
        for sp in ("top", "right"):
            A.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    main()
