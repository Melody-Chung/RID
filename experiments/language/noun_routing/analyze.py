"""noun_routing analysis (CPU): where is the object noun lost? Reads diagnose.py's raw.npz per model.

    python -m experiments.language.noun_routing.analyze --run pi0=runs/language/noun_routing/pi0 --run pi05=runs/language/noun_routing/pi05 \
        --out runs/language/noun_routing/report
"""

import argparse
import json
from pathlib import Path

import numpy as np

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]   # reference palette, fixed order
MODEL_NAME = {"pi0": "pi0-LIBERO", "pi05": "pi0.5-LIBERO"}
STAGES = ("init", "hover_hi", "hover_lo", "low")


def load(path):
    r = np.load(Path(path) / "raw.npz", allow_pickle=False)
    d = {k: r[k] for k in r.files if k != "info_json"}
    d["info"] = json.loads(str(r["info_json"]))
    st = d["info"]["states"]
    d["stage"] = np.array([st[i]["stage"] for i in d["state"]])
    d["task"] = np.array([st[i]["task"] for i in d["state"]])
    d["seed"] = np.array([st[i]["seed"] for i in d["state"]])
    return d


def per_state(d):
    """Records grouped by state: {state: [record indices ordered by noun]}."""
    out = {}
    for n, (s, j) in enumerate(zip(d["state"], d["noun"])):
        out.setdefault(int(s), {})[int(j)] = n
    return {s: [v[j] for j in sorted(v)] for s, v in out.items()}


def follow_matrix(aim_rows, n_obj):
    """F[p, o] = share of noises aiming at object o under prompt p."""
    return np.stack([np.bincount(a, minlength=n_obj)[:n_obj] / len(a) for a in aim_rows])


def noun_effect(F):
    """Mean over prompts of (share aiming at the named object) - (share aiming at it under the other prompts)."""
    n = F.shape[0]
    diag = np.diag(F)
    off = np.array([(F[:, p].sum() - F[p, p]) / (n - 1) for p in range(n)])
    return float(diag.mean()), float((diag - off).mean())


def behaviour(d, groups):
    rows = {}
    for key in ["all"] + list(STAGES) + ["task 58", "task 46"]:
        fol, eff, pe, ne, fl, flaim = [], [], [], [], [], []
        for s, recs in groups.items():
            stage, task = d["stage"][recs[0]], d["task"][recs[0]]
            if key in STAGES and stage != key or key.startswith("task") and f"task {task}" != key:
                continue
            n_obj = int(d["n_obj"][recs[0]])
            f, e = noun_effect(follow_matrix([d["aim"][r] for r in recs], n_obj))
            fol.append(f)
            eff.append(e)
            A = d["act10"][recs]                                   # (P, K, 10, 7)
            P, K = A.shape[:2]
            pe.append(np.mean([np.linalg.norm(A[p] - A[q], axis=(1, 2)).mean()
                               for p in range(P) for q in range(p + 1, P)]))
            ne.append(np.mean([np.linalg.norm(A[:, i] - A[:, j], axis=(1, 2)).mean()
                               for i in range(K) for j in range(i + 1, K)]))
            t = [r for r in recs if d["is_target"][r]][0]
            fl.append(d["floor"][t, 0])
            flaim.append(d["floor"][t, 1])
        rows[key] = dict(n_states=len(fol), follow=float(np.mean(fol)), noun_effect=float(np.mean(eff)),
                         prompt_effect=float(np.median(pe)), noise_effect=float(np.median(ne)),
                         floor=float(np.median(fl)), floor_aim_change=float(np.mean(flaim)))
    return rows


def attention(d):
    g = d["groups"].mean(2)                                          # (n, L, 6) heads averaged
    share = g.mean(0)                                                 # (L, 6)
    counts = d["ntok_counts"].astype(float).mean(0)                   # BOS / noun / other / rest token counts
    ntok = np.array([256, 256, counts[2], counts[3], counts[4], counts[5]])
    return share, share / ntok, float(1 - share.sum(-1).mean()), ntok


def grounding(d, groups, key):
    """Per layer: share of states x prompts where the named object gets the largest (prompt-specific) attention."""
    L = d[key].shape[1]
    raw, diff, named, other, chance = np.zeros(L), np.zeros(L), np.zeros(L), np.zeros(L), []
    n = 0
    for s, recs in groups.items():
        n_obj = int(d["n_obj"][recs[0]])
        M = d[key][recs][:, :, :n_obj]                                 # (P, L, O) with P == O
        D = M - M.mean(0, keepdims=True)
        for p in range(n_obj):
            raw += M[p].argmax(-1) == p
            diff += D[p].argmax(-1) == p
            named += M[p][:, p]
            other += np.delete(M[p], p, axis=-1).mean(-1)
            n += 1
            chance.append(1 / n_obj)
    return raw / n, diff / n, named / np.maximum(other, 1e-12), float(np.mean(chance))


def probe(d, groups):
    """Leave-one-seed-out nearest-centroid classifier of the named noun from image-token values (state-centred)."""
    X = d["probe"].astype(np.float64)                                  # (n, L, 2, 256)
    Xc = X.copy()
    for s, recs in groups.items():
        Xc[recs] -= X[recs].mean(0, keepdims=True)
    labels = np.array([f"{t}/{j}" for t, j in zip(d["task"], d["noun"])])
    L = X.shape[1]
    acc = np.zeros((L, 2))
    rel = np.linalg.norm(Xc, axis=-1).mean(0) / np.linalg.norm(X - Xc, axis=-1).mean(0)   # (L, 2)
    seeds = np.unique(d["seed"])
    total = 0
    for sd in seeds:
        tr, te = d["seed"] != sd, d["seed"] == sd
        cents = {lab: Xc[tr & (labels == lab)].mean(0) for lab in np.unique(labels[tr])}
        for r in np.where(te)[0]:
            task = d["task"][r]
            cands = [lab for lab in cents if lab.startswith(f"{task}/")]
            if not cands:                                              # smoke runs with a single seed
                continue
            dist = np.stack([np.linalg.norm(Xc[r] - cents[c], axis=-1) for c in cands])   # (C, L, 2)
            pred = np.array(cands)[dist.argmin(0)]
            acc += pred == labels[r]
            total += 1
    return acc / max(total, 1), rel


def patching(d):
    info = d["info"]
    S = d["pair_stats"]                                                # (pairs, variants, 6)
    out = {}
    for v, name in enumerate(info["variants"]):
        s = S[:, v]
        ok = ~np.isnan(s[:, 0])
        num, den = s[ok, 0], s[ok, 1]
        per = num / np.maximum(den, 1e-12)
        diff = s[ok, 2].sum()
        out[name] = dict(n_pairs=int(ok.sum()), transfer=float(num.sum() / max(den.sum(), 1e-12)),
                         transfer_median=float(np.median(per)) if ok.any() else float("nan"),
                         aim_follow=float(s[ok, 3].sum() / diff) if diff else float("nan"), n_aims_differ=int(diff))
    return out


def interventions(d, groups):
    names = d["info"]["interventions"]
    res = {}
    for k, name in enumerate(["base"] + names):
        fol, eff, dl = [], [], []
        for s, recs in groups.items():
            n_obj = int(d["n_obj"][recs[0]])
            rows = [d["aim"][r] if k == 0 else d["int_aim"][r, k - 1] for r in recs]
            f, e = noun_effect(follow_matrix(rows, n_obj))
            fol.append(f)
            eff.append(e)
            if k:
                dl.append(np.median(d["int_delta"][recs, k - 1]))
        res[name] = dict(follow=float(np.mean(fol)), noun_effect=float(np.mean(eff)),
                         action_change=float(np.median(dl)) if dl else 0.0)
    return res


def figures(out, R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "font.size": 9,
                         "axes.edgecolor": "#9c9c9c", "lines.linewidth": 2})
    models = list(R)
    # ---- Fig 1: attention of the action tokens
    fig, axes = plt.subplots(2, len(models), figsize=(5.2 * len(models), 6.4), squeeze=False, sharey="row")
    for c, m in enumerate(models):
        share, per_tok = R[m]["att_share"], R[m]["att_per_token"]
        L = np.arange(share.shape[0])
        for g, name in enumerate(R[m]["groups"]):
            axes[0, c].plot(L, share[:, g], color=COLORS[g], label=name)
        axes[0, c].set_title(f"{MODEL_NAME[m]}: action tokens' attention share", fontsize=9)
        axes[0, c].set_xlabel("layer")
        for g, name in [(0, "base image"), (3, "noun"), (4, "other prompt words")]:
            axes[1, c].plot(L, per_tok[:, g], color=COLORS[g], label=name)
        axes[1, c].set_yscale("log")
        axes[1, c].set_title("attention per token (share / token count)", fontsize=9)
        axes[1, c].set_xlabel("layer")
    for ax in axes.ravel():
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0, 0].legend(fontsize=7, frameon=False)
    axes[1, 0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig_attention.png", dpi=130)
    plt.close(fig)
    # ---- Fig 2: grounding and probe per layer
    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 3.6), squeeze=False, sharey=True)
    for c, m in enumerate(models):
        ax, r = axes[0, c], R[m]
        L = np.arange(len(r["ground_noun_diff"]))
        series = [("noun → named object (prefix)", r["ground_noun_diff"]),
                  ("action → named object", r["ground_act_diff"]),
                  ("probe: base image tokens", r["probe_acc"][:, 0]),
                  ("probe: wrist image tokens", r["probe_acc"][:, 1])]
        for g, (name, y) in enumerate(series):
            ax.plot(L, y, color=COLORS[g], label=name)
        ax.axhline(r["chance"], color="#9c9c9c", lw=1, ls="--")
        ax.text(L[-1], r["chance"] + 0.01, "chance", fontsize=7, color="#6b6b6b", ha="right")
        ax.set_ylim(0, 1)
        ax.set_xlabel("layer")
        ax.set_title(f"{MODEL_NAME[m]}: is the noun tied to the object?", fontsize=9)
    for ax in axes.ravel():
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0, 0].set_ylabel("accuracy")
    axes[0, 0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "fig_grounding.png", dpi=130)
    plt.close(fig)
    # ---- Fig 3: patching transfer and interventions
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    variants = [v for v in R[models[0]]["patch"] if not v.startswith("all")]
    y = np.arange(len(variants))
    h = 0.8 / len(models)
    for c, m in enumerate(models):
        vals = [R[m]["patch"][v]["transfer"] for v in variants]
        axes[0].barh(y + c * h, vals, height=h * 0.9, color=COLORS[c], label=MODEL_NAME[m])
    axes[0].set_yticks(y + h * (len(models) - 1) / 2, variants)
    axes[0].invert_yaxis()
    axes[0].axvline(0, color="#9c9c9c", lw=1)
    axes[0].set_xlabel("share of the prompt-switch effect reproduced (1 = all)")
    axes[0].set_title("Patching prompt B's keys/values into prompt A", fontsize=9)
    axes[0].legend(fontsize=7, frameon=False)
    names = list(R[models[0]]["interv"])
    y = np.arange(len(names))
    for c, m in enumerate(models):
        vals = [R[m]["interv"][n]["noun_effect"] for n in names]
        axes[1].barh(y + c * h, vals, height=h * 0.9, color=COLORS[c], label=MODEL_NAME[m])
    axes[1].set_yticks(y + h * (len(models) - 1) / 2, names)
    axes[1].invert_yaxis()
    axes[1].axvline(0, color="#9c9c9c", lw=1)
    axes[1].set_xlabel("noun effect on the aim (share points)")
    axes[1].set_title("Inference-time edits: does the aim follow the noun more?", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig_patching.png", dpi=130)
    plt.close(fig)


def example_maps(out, d, states_npz, model):
    """Noun-token attention over the base image for each noun at one hover state, at the best grounding layer."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    imgs = np.load(states_npz, allow_pickle=False)["image"]
    groups = per_state(d)
    cand = [s for s, recs in groups.items() if d["stage"][recs[0]] == "hover_hi" and d["task"][recs[0]] == 58]
    if not cand:
        return
    s = cand[0]
    recs = groups[s]
    layer = int(np.argmax(grounding(d, groups, "noun_obj")[1]))
    st = d["info"]["states"][s]
    fig, axes = plt.subplots(1, len(recs), figsize=(2.4 * len(recs), 2.7))
    for ax, r, w in zip(axes, recs, st["nouns"]):
        mp = d["noun_map"][r, layer].reshape(16, 16)
        ax.imshow(imgs[s])
        ax.imshow(np.kron(mp, np.ones((14, 14))), alpha=0.55, cmap="Blues")
        pix = np.asarray(st["pix"])
        ax.scatter(pix[:, 1], pix[:, 0], s=10, c="#f47230")
        ax.set_title(f"\"{w}\"", fontsize=8)
        ax.axis("off")
    fig.suptitle(f"{MODEL_NAME[model]}: noun tokens' attention over the base image, layer {layer} "
                 f"(task 58, seed {st['seed']}, hover_hi)", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f"fig_maps_{model}.png", dpi=130)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", action="append", required=True, help="name=path (name pi0 or pi05)")
    p.add_argument("--out", required=True)
    p.add_argument("--states", default="runs/language/noun_routing/states/states.npz")
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise SystemExit(f"{out}/summary.json exists; use a new --out")
    R, summary = {}, {}
    for spec in a.run:
        name, path = spec.split("=", 1)
        d = load(path)
        groups = per_state(d)
        share, per_tok, self_share, ntok = attention(d)
        gn = grounding(d, groups, "noun_obj")
        ga = grounding(d, groups, "act_obj")
        pacc, prel = probe(d, groups)
        R[name] = dict(groups=d["info"]["groups"], att_share=share, att_per_token=per_tok, ground_noun_diff=gn[1],
                       ground_act_diff=ga[1], probe_acc=pacc, chance=gn[3],
                       patch=patching(d) if "pair_stats" in d else {}, interv=interventions(d, groups))
        summary[name] = dict(config=d["info"]["config"], checks=d["info"]["checks"], n_states=len(groups),
                             n_records=int(len(d["state"])), behaviour=behaviour(d, groups),
                             attention_share_mean=dict(zip(d["info"]["groups"], share.mean(0).round(4).tolist())),
                             attention_suffix_self=self_share,
                             attention_per_token_mean=dict(zip(d["info"]["groups"], per_tok.mean(0).tolist())),
                             tokens=dict(zip(d["info"]["groups"], ntok.round(2).tolist())),
                             img_to_text_share=d["img_txt"].mean(0).round(4).tolist(),
                             grounding_noun=dict(raw=gn[0].round(3).tolist(), diff=gn[1].round(3).tolist(),
                                                 ratio=gn[2].round(3).tolist()),
                             grounding_action=dict(raw=ga[0].round(3).tolist(), diff=ga[1].round(3).tolist(),
                                                   ratio=ga[2].round(3).tolist()),
                             chance=gn[3], probe_acc_base=pacc[:, 0].round(3).tolist(),
                             probe_acc_wrist=pacc[:, 1].round(3).tolist(),
                             probe_rel_size_base=prel[:, 0].round(4).tolist(),
                             probe_rel_size_wrist=prel[:, 1].round(4).tolist(),
                             patching=R[name]["patch"], interventions=R[name]["interv"])
        example_maps(out, d, a.states, name)
    figures(out, R)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "summary.md").write_text(report(summary) + "\n")
    print((out / "summary.md").read_text())


def report(S):
    f = lambda x, n=2: "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{n}f}"
    md = ["# noun_routing: where is the object noun lost between the prompt and the action?", "",
          "Open loop on 80 simulator states (libero_90 58 and 46, seeds 100–109, 4 stages of a scripted descent), "
          "every object noun in the task's own sentence, 16 shared noises. Chance for an object choice = "
          f"{f(next(iter(S.values()))['chance'])}.", ""]
    md += ["## Checks", "", "| model | states | determinism | vs backend denoise | full-prefix patch = prompt B |",
           "|---|---:|---:|---:|---:|"]
    for m, s in S.items():
        c = s["checks"]
        md.append(f"| {MODEL_NAME[m]} | {s['n_states']} | {c.get('determinism_max_diff')} | "
                  f"{c.get('vs_backend_denoise_max_diff')} | {c.get('full_patch_max_diff')} |")
    md += ["", "## 1. Behaviour: does the aim follow the noun?", "",
           "follow = share of noises aiming at the named object; noun effect = follow minus the share aiming at "
           "that object when another noun is named (0 = the noun does nothing). Prompt / noise effect = median "
           "distance between internal actions (rows 0–9, 7 dims) for two prompts with the same noise / two noises "
           "with the same prompt; floor = the same prompt decoded with a batch-1 prefix (bf16 numerics).", "",
           "| model | subset | states | follow | noun effect | prompt effect | noise effect | numerical floor | "
           "floor: aim changes |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m, s in S.items():
        for k, b in s["behaviour"].items():
            md.append(f"| {MODEL_NAME[m]} | {k} | {b['n_states']} | {f(b['follow'])} | {f(b['noun_effect'])} | "
                      f"{f(b['prompt_effect'], 3)} | {f(b['noise_effect'], 3)} | {f(b['floor'], 3)} | "
                      f"{f(b['floor_aim_change'])} |")
    md += ["", "## 2. Attention of the action tokens (mean over layers)", "",
           "Share of the action queries' attention (heads, denoising steps, noises averaged); the rest goes to the "
           "action expert's own tokens. Per token = share / number of tokens in the group.", "",
           "| model | " + " | ".join(next(iter(S.values()))["attention_share_mean"]) + " | own tokens |",
           "|---|" + "---:|" * 7]
    for m, s in S.items():
        md.append(f"| {MODEL_NAME[m]} share | " + " | ".join(f(v, 3) for v in s["attention_share_mean"].values()) +
                  f" | {f(s['attention_suffix_self'], 3)} |")
        md.append(f"| {MODEL_NAME[m]} per token (×1000) | " +
                  " | ".join(f(1000 * v, 2) for v in s["attention_per_token_mean"].values()) + " | |")
        md.append(f"| {MODEL_NAME[m]} tokens | " + " | ".join(f(v, 1) for v in s["tokens"].values()) + " | |")
    md += ["", "Inside the prefix, image tokens give "
           + ", ".join(f"{MODEL_NAME[m]} {f(100 * np.mean(s['img_to_text_share']), 1)} %" for m, s in S.items())
           + " of their attention to the text (mean over layers).", ""]
    md += ["## 3. Grounding and probe (best layer, mean over layers)", "",
           "noun → object: within a state, the object whose patches get the largest noun-specific share of the noun "
           "tokens' attention (prompt minus the mean over prompts) is the named one. action → object: the same for "
           "the action tokens' attention. Probe: leave-one-seed-out nearest-centroid classifier of the noun from "
           "state-centred image-token values.", "",
           "| model | noun → object best (layer) / mean | named / other object attention (ratio of sums), best | action → object "
           "best (layer) / mean | probe base best (layer) | probe wrist best (layer) | noun-induced change of base "
           "image values (rel., max over layers) |", "|---|---:|---:|---:|---:|---:|---:|"]
    for m, s in S.items():
        gn, ga = np.array(s["grounding_noun"]["diff"]), np.array(s["grounding_action"]["diff"])
        pb, pw = np.array(s["probe_acc_base"]), np.array(s["probe_acc_wrist"])
        md.append(f"| {MODEL_NAME[m]} | {f(gn.max())} (L{gn.argmax()}) / {f(gn.mean())} | "
                  f"{f(max(s['grounding_noun']['ratio']))} | {f(ga.max())} (L{ga.argmax()}) / {f(ga.mean())} | "
                  f"{f(pb.max())} (L{pb.argmax()}) | {f(pw.max())} (L{pw.argmax()}) | "
                  f"{f(max(s['probe_rel_size_base']), 4)} |")
    md += ["", "## 4. Patching: prompt B's keys/values into prompt A", "",
           "transfer = Σ⟨a_patch − a_A, a_B − a_A⟩ / Σ|a_B − a_A|² over noises and pairs (target noun ↔ each other "
           "noun, both orders); aim follows = share of the noises whose aim differs between A and B where the patched "
           "decode aims like B. 'all Lx-y' needs texts with the same token count.", "",
           "| variant | " + " | ".join(f"{MODEL_NAME[m]} transfer | aim follows | pairs" for m in S) + " |",
           "|---|" + "---:|---:|---:|" * len(S)]
    for v in next(iter(S.values()))["patching"]:
        row = []
        for m, s in S.items():
            pp = s["patching"].get(v, {})
            row.append(f"{f(pp.get('transfer'))} | {f(pp.get('aim_follow'))} | {pp.get('n_pairs', 0)} "
                       f"({pp.get('n_aims_differ', 0)} noises differ)")
        md.append(f"| {v} | " + " | ".join(row) + " |")
    md += ["", "## 5. Inference-time edits", "",
           "Attention bias on the prefix keys in every action-expert layer (mute = −30; ×4 / ×16 = +log 4 / +log 16 on "
           "the noun tokens); image extrapolation = the image tokens' keys/values moved α times as far from the "
           "mean over nouns. action change = median distance from the unedited decode (same units as §1).", "",
           "| edit | " + " | ".join(f"{MODEL_NAME[m]} follow | noun effect | action change" for m in S) + " |",
           "|---|" + "---:|---:|---:|" * len(S)]
    for k in next(iter(S.values()))["interventions"]:
        md.append(f"| {k} | " + " | ".join(
            f"{f(s['interventions'][k]['follow'])} | {f(s['interventions'][k]['noun_effect'])} | "
            f"{f(s['interventions'][k]['action_change'], 3)}" for s in S.values()) + " |")
    md += ["", "Figures: `fig_attention.png`, `fig_grounding.png`, `fig_patching.png`, `fig_maps_<model>.png`."]
    return "\n".join(md)


if __name__ == "__main__":
    main()
