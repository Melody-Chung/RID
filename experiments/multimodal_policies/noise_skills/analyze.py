"""noise_skills analysis. python -m experiments.multimodal_policies.noise_skills.analyze --root runs/multimodal_policies/noise_skills/skills --out runs/multimodal_policies/noise_skills/skills/report [--names flow_s0_k2]"""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.multimodal_policies.avoiding.sim import EDGES, LEVEL_Y, OBST

ARMS = dict(alone="policy alone", fresh="ordinary noise, held", skill_b4="noise skill, B4 mean and sd only", skill="**noise skill, refined**", skill_all="noise skill, one per direction for all rows",
            skill_once="noise skill, first 5 steps only", push="shared direction, fixed push", random="skill mean turned to a random direction", res_hold="**fixed residual, held**",
            res_once="fixed residual, first 5 steps only", res_match="residual as large as the skill's effect", ctrl="feedback controller (reference; knows the gap)")
COL = dict(alone="#8a8a8a", fresh="#bdbdbd", skill_b4="#f7b68f", skill="#f47230", skill_all="#b7430f", skill_once="#f3c262", push="#7a5af8", random="#d9d0fb", res_hold="#257de0", res_once="#7db4f0",
           res_match="#bcd8f7", ctrl="#0b3c86")
SK = [(L, S) for L in range(3) for S in (-1, 1)]
nm = lambda k: f"row {k[0] + 1} {'down (+x)' if k[1] > 0 else 'up (−x)'}"
per = lambda v: f"{np.mean(v):.2f}" + (f" ({' / '.join(f'{x:.2f}' for x in v)})" if len(v) > 1 else "")


def val(D, arm, key="good", sel=lambda m: True):
    return [float(np.mean([m[key] for m in d["arms"][arm] if sel(m)])) for d in D]


def diff(D, x, y, key="good", sel=lambda m: True):
    """Paired difference; bootstrap over (seed, stream) units, all rows of a stream together."""
    U, seeds = [], []
    for d in D:
        g = {}
        for a, b in zip(d["arms"][x], d["arms"][y]):
            if sel(a):
                g.setdefault(a["stream"], []).append(float(a[key]) - float(b[key]))
        U += [np.array(v) for v in g.values()]
        seeds.append(100 * float(np.mean(np.concatenate(list(g.values())))))
    rng = np.random.default_rng(0)
    s, n = np.array([u.sum() for u in U]), np.array([len(u) for u in U])
    i = rng.integers(0, len(U), (4000, len(U)))
    b = 100 * s[i].sum(1) / n[i].sum(1)
    return dict(mean=float(100 * s.sum() / n.sum()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), seeds=seeds)


fd = lambda d: f"{d['mean']:+.0f} ({d['lo']:+.0f} to {d['hi']:+.0f}) [{' / '.join(f'{v:+.0f}' for v in d['seeds'])}]"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="runs/multimodal_policies/noise_skills/skills")
    p.add_argument("--out", default="runs/multimodal_policies/noise_skills/skills/report")
    p.add_argument("--names", nargs="*")
    a = p.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise SystemExit(f"{out}/summary.json exists; use a new --out")
    names = a.names or sorted(f.stem for f in (root / "data").glob("*.json"))
    D, Z = [json.load(open(root / "data" / f"{n}.json")) for n in names], [np.load(root / "data" / f"{n}.npz") for n in names]
    n = len(D[0]["arms"]["alone"])
    main_d = diff(D, "skill", "res_hold")
    m, same = main_d["mean"], len({np.sign(v) for v in main_d["seeds"]}) == 1
    verdict = "noise skills are the better fixed command" if m >= 20 and main_d["lo"] > 0 and same else "no advantage in success" if abs(m) <= 10 else "the fixed residual is better" if m <= -10 else "mixed"
    md = ["# noise_skills: a library of noise skills against a fixed action residual (D3IL Avoiding)", "",
          f"Policies: {', '.join(names)} (2,000 training steps). {n} paired episodes per arm and policy: right after the hand has passed a row (row 1: at the start) it is told to take the neighbouring gap of the "
          "next row. Every arm has one fixed setting per row and direction, the same at every state. Main metric: commanded gap taken and goal reached without a collision. In brackets: each training.", "",
          "## All arms", "", "| arm | **all rows** | row 1 | row 2 | row 3 | moved the commanded way | collisions | distance of the first steered chunk from the policy's own chunks (cm) | peak hand speed (cm / step) | noise size z²/n |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    own = np.median([x["own_nn_cm"] for d in D for x in d["arms"]["alone"]])
    S = dict(policies=names, arms={}, verdict=verdict)
    for k, lab in ARMS.items():
        r = [np.mean(val(D, k, sel=lambda x, L=L: x["L"] == L)) for L in range(3)]
        q = {v: float(np.median([x[v] for d in D for x in d["arms"][k]])) for v in ("nn_cm", "speed", "typ")}
        S["arms"][k] = dict(all=val(D, k), rows=r, moved=np.mean(val(D, k, "moved")), collided=val(D, k, "collided"), **q,
                            collided_rows=[float(np.mean(val(D, k, "collided", lambda x, L=L: x["L"] == L))) for L in range(3)])
        s = S["arms"][k]
        md.append(f"| {lab} | {per(s['all'])} | " + " | ".join(f"{x:.2f}" for x in r) + f" | {s['moved']:.2f} | {per(s['collided'])} | {q['nn_cm']:.2f} | {q['speed']:.1f} | {q['typ']:.2f} |")
    md += ["", f"Medians for the last three columns. The policy's own chunks are {own:.2f} cm from each other (nearest neighbour).", "", "Collisions per row:", "",
           "| arm | row 1 | row 2 | row 3 |", "|---|---:|---:|---:|"] + [f"| {ARMS[k]} | " + " | ".join(f"{x:.2f}" for x in S["arms"][k]["collided_rows"]) + " |" for k in ("fresh", "skill", "skill_all", "res_hold", "res_once", "ctrl")]
    md += ["", "## Paired differences, points (95 % interval over seed × stream) [each training]", "", "| comparison | commanded gap and goal | collisions |", "|---|---|---|"]
    S["diff"] = {}
    for x, y in (("skill", "res_hold"), ("skill", "res_once"), ("skill_once", "res_once"), ("skill", "res_match"), ("skill", "fresh"), ("skill", "random"), ("skill", "skill_b4"), ("skill_b4", "fresh"), ("skill", "skill_all"),
                 ("skill", "push"), ("skill_all", "res_hold"), ("skill", "ctrl")):
        g, c = diff(D, x, y), diff(D, x, y, "collided")
        S["diff"][f"{x} - {y}"] = dict(good=g, collided=c)
        md.append(f"| {x} − {y} | {fd(g)} | {fd(c)} |")
    S["rows"] = {}
    md += ["", "| `skill` − `res_hold` by row | commanded gap and goal | collisions |", "|---|---|---|"]
    for L in range(3):
        g, c = diff(D, "skill", "res_hold", sel=lambda x: x["L"] == L), diff(D, "skill", "res_hold", "collided", sel=lambda x: x["L"] == L)
        S["rows"][f"row{L + 1}"] = dict(good=g, collided=c)
        md.append(f"| row {L + 1} | {fd(g)} | {fd(c)} |")
    md += ["", f"**By the rule of section 5: {verdict}.**", "", "| does the skill work on a row? (≥ 0.60 and ≥ 20 points above ordinary noise) | skill | ordinary noise | works |", "|---|---:|---:|---|"]
    for L in range(3):
        x, y = S["arms"]["skill"]["rows"][L], S["arms"]["fresh"]["rows"][L]
        md.append(f"| row {L + 1} | {x:.2f} | {y:.2f} | **{'yes' if x >= .6 and x - y >= .2 else 'no'}** |")
    md += ["", "## By row and direction", "", "| command | test episodes (all trainings) | ordinary noise | skill, B4 statistics | skill, refined | residual, held | B4 noises behind the skill (each training) | residual set to (cm per step) | skill's own effect, cm per step |", "|---|---:|---:|---:|---:|---:|---|---|---|"]
    for k in SK:
        f = lambda x: x["L"] == k[0] and x["S"] == k[1]
        g = lambda arm: np.mean([x["good"] for d in D for x in d["arms"][arm] if f(x)])
        j = f"{k[0]}|{k[1]}"
        md.append(f"| {nm(k)} | {sum(f(x) for d in D for x in d['arms']['alone'])} | {g('fresh'):.2f} | {g('skill_b4'):.2f} | {g('skill'):.2f} | {g('res_hold'):.2f} | {' / '.join(str(d['b4_n'][j]) for d in D)} | "
                  f"{' / '.join(str(d['settings'][f'res_hold|{j}']) for d in D)} | {' / '.join(f'''{d['match_cm'][j]:.2f}''' for d in D)} |")
    md += ["", "Success of the sampled noises during refinement (calibration states):", "", "| command | " + " | ".join(f"round {i + 1}" for i in range(len(D[0]["refine"]))) + " |", "|---|" + "---:|" * len(D[0]["refine"])]
    md += [f"| {nm(k)} | " + " | ".join(f"{np.mean([d['refine'][i][f'{k[0]}|{k[1]}']['success'] for d in D]):.2f}" for i in range(len(D[0]["refine"]))) + " |" for k in SK]
    u = lambda v: v / np.linalg.norm(v)
    cos = lambda z, i, j: float(u(z[f"mu_{i[0]}|{i[1]}"]) @ u(z[f"mu_{j[0]}|{j[1]}"]))
    md += ["", "## Are the skills alike?", "", "Cosine between skill means, mean over trainings (opposite directions should be negative):", "", "| | " + " | ".join(nm(k) for k in SK) + " |", "|---|" + "---:|" * 6]
    C = np.mean([[[cos(z, i, j) for j in SK] for i in SK] for z in Z], 0)
    md += [f"| {nm(k)} | " + " | ".join(f"{x:+.2f}" for x in C[i]) + " |" for i, k in enumerate(SK)]
    S["cos"] = C.tolist()
    md += ["", "## Sanity", "", f"- reference episodes run twice: same route and outcome in {', '.join(f'''{d['repeat_same']:.2f}''' for d in D)}; largest path difference {', '.join(f'''{d['repeat_diff_mm']:.1f}''' for d in D)} mm",
           f"- policy alone, success of the base episodes: {', '.join(f'''{d['base_success']:.2f}''' for d in D)}", "", "![](fig_arms.png)", "", "![](fig_skills.png)", "", "![](fig_paths.png)"]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    (out / "summary.json").write_text(json.dumps(S, indent=1))
    figures(out, D, Z, S)
    print("\n".join(md))


def scene(a, L, gap=None):
    import matplotlib.pyplot as plt
    if gap is not None:
        e = [0.16, *EDGES[L], 0.84]
        a.plot([LEVEL_Y[L]] * 2, [e[gap], e[gap + 1]], color="#8fd6a6", lw=6, zorder=0, solid_capstyle="butt")
    for x, y, r in OBST:
        a.add_patch(plt.Circle((y, x), r, color="#d63031", zorder=2))
    a.axvline(0.35, color="#2ca25f", lw=1.5)
    a.set(xlim=(-0.33, 0.41), ylim=(0.84, 0.16), aspect="equal", xticks=[], yticks=[])


def figures(out, D, Z, S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "axes.titlesize": 10})
    keys = list(ARMS)[1:]
    lab = [ARMS[k].replace("*", "") for k in keys]
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.6), sharey=True)
    y = np.arange(len(keys))[::-1]
    for a, f, t in ((ax[0], lambda k: S["arms"][k]["all"], "commanded gap taken and goal reached"), (ax[1], lambda k: S["arms"][k]["collided"], "collisions"), (ax[2], lambda k: [S["arms"][k]["nn_cm"]], "distance from the policy's own chunks (cm, median)")):
        a.barh(y, [np.mean(f(k)) for k in keys], color=[COL[k] for k in keys], height=.72)
        for i, k in zip(y, keys):
            v = f(k)
            if len(v) > 1:
                a.plot(v, [i] * len(v), ".", color="black", ms=4)
            a.text(max(v) + (.015 if a is not ax[2] else .05), i, f"{np.mean(v):.2f}", va="center", fontsize=8.5)
        a.set_title(t)
        a.grid(axis="x", color="#ececec")
        a.set_axisbelow(True)
    ax[0].set_yticks(y, lab)
    for a in ax[:2]:
        a.set_xlim(0, 1.08)
    fig.suptitle(f"{len(D)} training(s) × {len(D[0]['arms']['alone'])} paired episodes; dots: trainings", x=.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, .97))
    fig.savefig(out / "fig_arms.png", dpi=115)
    plt.close(fig)
    # ---- the skills: means as 16 x 2 maps, and samples projected on the down-minus-up axis
    z = Z[0]
    fig, ax = plt.subplots(2, 6, figsize=(17, 6.6), gridspec_kw=dict(height_ratios=[1.1, 1]))
    rng = np.random.default_rng(0)
    for i, k in enumerate(SK):
        a = ax[0, i]
        im = a.imshow(z[f"mu_{k[0]}|{k[1]}"].reshape(16, 2).T, cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto")
        a.set_yticks([0, 1], ["x (sideways)", "y (forward)"] if i == 0 else ["", ""])
        a.set_title(f"{nm(k)}: mean of the skill")
        a.set_xlabel("step of the chunk")
    fig.colorbar(im, ax=ax[0, -1], label="sigma")
    for L in range(3):
        a = plt.subplot2grid((2, 3), (1, L), fig=fig)
        for q in (2 * L, 2 * L + 1):
            ax[1, q].remove()
        u = z[f"mu_{L}|1"] - z[f"mu_{L}|-1"]
        u = u / np.linalg.norm(u)
        o = rng.standard_normal(32)
        o -= (o @ u) * u
        o /= np.linalg.norm(o)
        for lab2, c, mu, sd in (("ordinary noise", "#cccccc", np.zeros(32), np.ones(32)), ("skill: up", "#257de0", z[f"mu_{L}|-1"], z[f"sd_{L}|-1"]), ("skill: down", "#f47230", z[f"mu_{L}|1"], z[f"sd_{L}|1"])):
            X = mu + sd * rng.standard_normal((200, 32))
            a.scatter(X @ u, X @ o, s=7, color=c, label=lab2, alpha=.8)
        a.set(xlabel="from the up skill to the down skill (sigma)", ylabel="an unrelated direction", title=f"row {L + 1}: 200 samples of each skill")
        a.legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Noise skills, training seed 0", x=.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, .97))
    fig.savefig(out / "fig_skills.png", dpi=110)
    plt.close(fig)
    # ---- paths: per row and direction, first episodes, training seed 0
    cols = ("alone", "fresh", "skill", "res_hold", "res_once")
    fig, ax = plt.subplots(6, len(cols), figsize=(3.4 * len(cols), 18.5))
    for i, k in enumerate(SK):
        idx = [j for j, m in enumerate(D[0]["arms"]["alone"]) if m["L"] == k[0] and m["S"] == k[1]]
        g = D[0]["arms"]["alone"][idx[0]]["want"] if idx else None
        want = [j for j in idx if D[0]["arms"]["alone"][j]["want"] == g][:15]
        for q, n in enumerate(cols):
            a = ax[i, q]
            scene(a, k[0], g)
            for j in want:
                m, p, t = D[0]["arms"][n][j], z[f"path_{n}"][j], int(z["t0"][j])
                p = p[~np.isnan(p[:, 0])]
                a.plot(p[: t + 1, 1], p[: t + 1, 0], color="#c9c9c9", lw=.7)
                ok = m["good"] or n == "alone"
                a.plot(p[t:, 1], p[t:, 0], color=COL[n] if ok else "#222222", ls="-" if ok else ":", lw=1.1)
                if m["collided"]:
                    a.plot(p[-1, 1], p[-1, 0], "kx", ms=5, zorder=5)
            v = [D[0]["arms"][n][j]["good"] for j in idx]
            a.set_title(ARMS[n].replace("*", "") + (f": {np.mean(v):.2f}" if n != "alone" and v else ""), fontsize=9)
            if q == 0:
                a.set_ylabel(nm(k))
    fig.suptitle("Training seed 0, episodes with the same commanded gap (green). Grey: before the command. Colour: commanded gap and goal reached. Black dotted: not; x: collision.\n"
                 "Number: all test episodes of this row and direction.", x=.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, .975))
    fig.savefig(out / "fig_paths.png", dpi=95)
    plt.close(fig)


if __name__ == "__main__":
    main()
