"""avoiding_pi05 analysis (CPU): multimodality of the D3IL-Avoiding pi0.5 at one fixed start.

    python -m experiments.multimodal_policies.avoiding_pi05.analyze_routes --run runs/multimodal_policies/avoiding_pi05/routes/fixed50 [--openloop runs/multimodal_policies/avoiding_pi05/routes/openloop] \
        --out runs/multimodal_policies/avoiding_pi05/routes/report
Closed loop (one rollout per noise seed, same start): success, collisions, routes (D3IL 9-bit mode code), number of
distinct routes, D3IL's normalised route entropy (log base 24, over successes), side at each obstacle level, and
whether the first chunk's noise predicts the side taken at the first obstacle (AUC).
Open loop (many noises at saved states): spread of the chunk end point, and whether it splits in two along x
(two-means between/total variance vs a Gaussian null of the same n; 1D Gaussian ~ 2/pi = 0.64).
"""

import argparse
import json
from pathlib import Path

import numpy as np

OBST = [(0.5, -0.1), (0.425, 0.08), (0.575, 0.08), (0.35, 0.26), (0.5, 0.26), (0.65, 0.26)]
GOAL_Y = -0.1 + 2.5 * 0.18
L1 = {0: "left", 1: "right"}            # x < 0.5 / x > 0.5 at the first obstacle (D3IL bits 0, 1)
L2 = {2: "outer-", 3: "middle", 4: "outer+"}
L3 = {5: "a", 6: "b", 7: "c", 8: "d"}


def route_name(bits):
    b = np.flatnonzero(np.asarray(bits) > 0.5)
    part = lambda m: next((m[i] for i in b if i in m), "-")
    return f"{part(L1)}/{part(L2)}/{part(L3)}"


def entropy24(modes):
    if not len(modes):
        return float("nan")
    _, c = np.unique(modes, return_counts=True)
    q = c / c.sum()
    return float(-(q * np.log(q) / np.log(24)).sum())


def auc(score, y):
    y = np.asarray(y, bool)
    if y.all() or (~y).all():
        return float("nan")
    r = np.argsort(np.argsort(score)) + 1
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def split_ratio(x):
    """Best two-group split of 1D x: between-group / total variance (1 = two points, ~0.64 = one Gaussian)."""
    x = np.sort(np.asarray(x, float))
    n, tot = len(x), np.var(x) * len(x)
    if tot <= 0:
        return 0.0
    c = np.cumsum(x)
    best = 0.0
    for k in range(1, n):
        m1, m2 = c[k - 1] / k, (c[-1] - c[k - 1]) / (n - k)
        best = max(best, k * (n - k) / n * (m1 - m2) ** 2)
    return best / tot


def null_p99(n, reps=2000, seed=0):
    rng = np.random.default_rng(seed)
    return float(np.percentile([split_ratio(rng.standard_normal(n)) for _ in range(reps)], 99))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--openloop", default="")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    E = json.load(open(Path(a.run) / "episodes.json"))
    eps = E["episodes"]
    arr = np.load(Path(a.run) / "arrays.npz")
    n = len(eps)
    succ = np.array([e["success"] for e in eps])
    coll = np.array([e["collided"] for e in eps])
    names = [route_name(e["mode_bits"]) if e["mode_bits"] else "-/-/-" for e in eps]
    modes = np.array([e["mode"] for e in eps])
    ok_routes = [names[i] for i in range(n) if succ[i]]
    u, c = np.unique(ok_routes, return_counts=True) if ok_routes else (np.array([]), np.array([]))
    order = np.argsort(-c)
    side = np.array([1 if (e["mode_bits"] or [0, 0])[1] > 0.5 else (0 if (e["mode_bits"] or [0, 0])[0] > 0.5 else -1)
                     for e in eps])
    has = side >= 0
    Z0 = arr["noise0"]
    auc_x = auc(Z0[has][:, :, 0].mean(1), side[has] == 1) if has.sum() > 3 else float("nan")
    auc_y = auc(Z0[has][:, :, 1].mean(1), side[has] == 1) if has.sum() > 3 else float("nan")
    first = arr["chunks"][:, 0]                                    # (E, H, 2) first chunk per episode
    auc_chunk = auc(first[has][:, :, 0].sum(1), side[has] == 1) if has.sum() > 3 else float("nan")
    res = dict(n=n, success=float(succ.mean()), collided=float(coll.mean()),
               distinct_routes_success=int(len(u)), entropy24_success=entropy24(modes[succ]),
               routes=[[str(u[i]), int(c[i])] for i in order],
               first_obstacle_right=float((side == 1).sum() / max(has.sum(), 1)), first_obstacle_passed=int(has.sum()),
               auc_first_noise_x=auc_x, auc_first_noise_y=auc_y, auc_first_chunk_dx=auc_chunk, args=E["args"])
    md = ["# avoiding_pi05: D3IL Avoiding, pi0.5 (fine-tuned by a third party), one fixed start, one closed-loop rollout per "
          "noise seed", "",
          f"Variant: prompt '{E['args']['prompt']}', horizon {E['args']['horizon']}, exec {E['args']['exec']}, discrete "
          f"state {not E['args']['no_discrete_state']}, wrist {E['args']['wrist']}.", "",
          f"- rollouts: {n}; **success {succ.mean():.0%}**, collisions {coll.mean():.0%}",
          f"- **distinct routes among successes: {len(u)}** (the human demos cover 24); D3IL route entropy "
          f"(log base 24, successes): **{res['entropy24_success']:.2f}** (0 = one route, 1 = all 24 equally)",
          f"- first obstacle: right side {res['first_obstacle_right']:.0%} of {has.sum()} rollouts that reached it",
          f"- does the first re-plan decide the first-obstacle side? AUC of the first chunk's x drift "
          f"{auc_chunk:.2f}; of its noise (mean over rows, x dim) {auc_x:.2f}, (y dim) {auc_y:.2f} (0.5 = no "
          "information)", "",
          "| route (first obstacle / second level / third level) | successes |", "|---|---:|"]
    md += [f"| {u[i]} | {c[i]} |" for i in order]
    if a.openloop:
        o = np.load(Path(a.openloop) / "openloop.npz")
        A = o["actions"]                                           # (S, N, H, 2)
        endx, endy = A[..., 0].sum(2), A[..., 1].sum(2)            # chunk end point relative to the desired pose (m)
        N = A.shape[1]
        p99 = null_p99(N)
        rat = np.array([split_ratio(x) for x in endx])
        st = o["state"]
        rows = []
        for s in range(len(A)):
            rows.append(dict(episode=int(o["episode"][s]), t=int(o["t"][s]), x=float(st[s, 2]), y=float(st[s, 3]),
                             sd_x_cm=float(endx[s].std() * 100), sd_y_cm=float(endy[s].std() * 100),
                             mean_dx_cm=float(endx[s].mean() * 100), split=float(rat[s]),
                             two_sided=bool(rat[s] > p99 and (endx[s] > np.median(endx[s])).any())))
        res["openloop"] = dict(noises=N, null_p99=p99, states=rows,
                               share_two_sided=float(np.mean([r["two_sided"] for r in rows])))
        md += ["", f"## Open loop: {N} noises at each of {len(A)} saved re-plan states", "",
               f"- states where the chunk end point splits in two along x beyond a Gaussian null (two-means ratio > "
               f"{p99:.2f}, the null's 99th percentile): **{res['openloop']['share_two_sided']:.0%}**",
               f"- spread of the chunk end point: x sd median {np.median([r['sd_x_cm'] for r in rows]):.2f} cm, y sd "
               f"median {np.median([r['sd_y_cm'] for r in rows]):.2f} cm", "",
               "| episode | step | hand y (m) | x sd cm | split ratio | two-sided |", "|---:|---:|---:|---:|---:|---|"]
        md += [f"| {r['episode']} | {r['t']} | {r['y']:+.3f} | {r['sd_x_cm']:.2f} | {r['split']:.2f} | "
               f"{'yes' if r['two_sided'] else ''} |" for r in rows]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    json.dump(res, open(out / "summary.json", "w"), indent=1)
    figure(out, arr, eps, names, succ, a.openloop)
    print("\n".join(md[:12]))


def figure(out, arr, eps, names, succ, openloop):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = 3 if openloop else 2
    fig, ax = plt.subplots(1, k, figsize=(5.2 * k, 5))
    P = arr["paths"]
    rn = sorted(set(names))
    cmap = plt.get_cmap("tab20")
    for i in range(len(P)):
        q = P[i][~np.isnan(P[i, :, 0])]
        ax[0].plot(q[:, 1], q[:, 0], color=cmap(rn.index(names[i]) % 20) if succ[i] else "0.6",
                   lw=1.0 if succ[i] else 0.6, alpha=0.8)
    for (x, y) in OBST:
        ax[0].add_patch(plt.Circle((y, x), 0.025, color="#d62728"))
    ax[0].axvline(GOAL_Y, color="g", lw=1)
    ax[0].set_xlabel("y (forward, m)"); ax[0].set_ylabel("x (m)"); ax[0].set_aspect("equal")
    ax[0].set_title("(a) hand paths, one per noise seed (colour = route, grey = fail)", loc="left", fontsize=9)
    r, c = np.unique([names[i] for i in range(len(names)) if succ[i]], return_counts=True)
    o = np.argsort(-c)
    ax[1].barh(range(len(o)), c[o], color="#257de0")
    ax[1].set_yticks(range(len(o))); ax[1].set_yticklabels(r[o], fontsize=7); ax[1].invert_yaxis()
    ax[1].set_xlabel("successful rollouts")
    ax[1].set_title("(b) routes taken", loc="left", fontsize=9)
    if openloop:
        ol = np.load(Path(openloop) / "openloop.npz")
        A = ol["actions"]
        st = ol["state"]
        sel = [s for s in range(len(A)) if int(ol["episode"][s]) == int(ol["episode"][0])]
        for s in sel[::max(len(sel) // 8, 1)]:
            ex, ey = st[s, 0] + A[s, :, :, 0].sum(1), st[s, 1] + A[s, :, :, 1].sum(1)
            ax[2].scatter(ey, ex, s=3, alpha=0.5)
            ax[2].plot(st[s, 1], st[s, 0], "k.", ms=4)
        for (x, y) in OBST:
            ax[2].add_patch(plt.Circle((y, x), 0.025, color="#d62728"))
        ax[2].set_aspect("equal"); ax[2].set_xlabel("y (m)")
        ax[2].set_title("(c) chunk end points over noises at states of one rollout", loc="left", fontsize=9)
    for x in ax:
        for sp in ("top", "right"):
            x.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "fig_routes.png", dpi=130)


if __name__ == "__main__":
    main()
