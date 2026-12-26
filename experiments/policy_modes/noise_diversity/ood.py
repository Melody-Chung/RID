"""noise_diversity-OOD: what does out-of-distribution noise do, compared with ordinary noise, on pi0-DROID / pi0.5-DROID / pi0-LIBERO?

OOD is defined on the noise NORM, not per element: for z ~ N(0, I) in n dims, |z|^2/n = 1 +- sqrt(2/n)
(n = 10x32 = 320 for DROID pi0, 15x32 = 480 pi0.5, 50x32 = 1600 LIBERO). Per element, |z_i| > 2 happens for 4.6 % of the
entries of EVERY ordinary sample, so "an element beyond 2 sd" is not OOD.
Conditions per state (same observation):
  in      z ~ N(0, I), 32 samples (first 16 = reference cloud, last 16 = in-distribution test)
  inflate s * z, s in (1.5, 2, 3)                  |z|^2/n = s^2   (16 each)
  shift   z + m, |m|^2/n = s^2 - 1, s in (1.5, 2)  same norm as inflate, but a fixed offset direction (16 each)
Per condition (8 executed steps, hand displacement cm):
  spread    PC1 sd of the 16 displacements                     (does OOD noise buy more diversity?)
  maha      median Mahalanobis distance from the reference cloud (does it leave pi0's own action cloud?)
  shift_cm  |mean displacement - reference mean|
  jerk      mean |2nd difference| of the motion actions, ratio to the in-distribution test samples
  sat       share of motion-action entries beyond the action limit (|a| > 1)
Usage: python -m experiments.policy_modes.noise_diversity.ood --model pi0_droid|pi05_droid|pi0_libero --out runs/policy_modes/noise_diversity/finetuned
       python -m experiments.policy_modes.noise_diversity.ood --analyze --out runs/policy_modes/noise_diversity/finetuned
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from rid.deps import DROID, PI0_LIBERO

H_EXEC, N_STATES, K_REF, K_C = 8, 40, 32, 16
CONDS = [("in", 1.0), ("inflate", 1.5), ("inflate", 2.0), ("inflate", 3.0), ("shift", 1.5), ("shift", 2.0)]


def make_noise(rng, shape):
    Z = [rng.standard_normal((K_REF,) + shape)]
    n = int(np.prod(shape))
    for kind, s in CONDS[1:]:
        z = rng.standard_normal((K_C,) + shape)
        if kind == "inflate":
            Z.append(s * z)
        else:
            m = rng.standard_normal(shape)
            m *= np.sqrt((s * s - 1) * n) / np.linalg.norm(m)
            Z.append(z + m[None])
    return np.concatenate(Z).astype(np.float32)


def split(X):
    out, i = [X[:K_REF]], K_REF
    for _ in CONDS[1:]:
        out.append(X[i:i + K_C])
        i += K_C
    return out


def run_droid(cfg_name, ckpt, root):
    import jax
    import jax.numpy as jnp
    from openpi.models import model as _model
    from openpi.policies import policy_config
    from openpi.training import config as _config
    from rid.droid_data import fk
    cfg = _config.get_config(cfg_name)
    policy = policy_config.create_trained_policy(cfg, ckpt)
    H, A = cfg.model.action_horizon, cfg.model.action_dim
    F = np.load(root / "frames.npz")
    calib = json.load(open(root / "calib.json"))
    scale, tool = np.asarray(calib["jv_scale"]), calib["fk_tool"]
    B = 16
    key = jax.random.key(0)
    idx = np.linspace(0, len(F["t"]) - 1, N_STATES).round().astype(int)
    rng = np.random.default_rng(1)
    res = []
    for i in idx:
        inp = policy._input_transform({"observation/exterior_image_1_left": F["front"][i],
                                       "observation/wrist_image_left": F["wrist"][i],
                                       "observation/joint_position": F["joint"][i].astype(np.float32),
                                       "observation/gripper_position": F["gripper"][i].astype(np.float32),
                                       "prompt": str(F["prompt"][i])})
        Z = make_noise(rng, (H, A))
        X = []
        for s in range(0, len(Z), B):
            batch = jax.tree.map(lambda x: jnp.broadcast_to(jnp.asarray(x)[None], (B,) + np.shape(x)), inp)
            X.append(np.asarray(policy._sample_actions(key, _model.Observation.from_dict(batch),
                                                       noise=jnp.asarray(Z[s:s + B])), np.float32))
        X = np.concatenate(X)
        E = np.stack([policy._output_transform({"state": np.asarray(inp["state"]), "actions": x})["actions"] for x in X])
        v = E[:, :H_EXEC, :7]
        q = F["joint"][i][None, None] + np.cumsum(np.clip(v, -1, 1) * scale, axis=1)
        D = (fk(q[:, -1], tool) - fk(F["joint"][i], tool)[None]) * 100
        res.append((D, v, Z))
        print(f"[noise_diversity] {cfg_name} state {len(res)}/{N_STATES}", flush=True)
    return res


def run_libero(ckpt, probe, root_l):
    from rid.pi0_libero import Pi0LiberoBackend
    from rid.mapper import NoiseMapper, calibrate
    b = Pi0LiberoBackend(ckpt, 16, 10)
    mapper = NoiseMapper(calibrate(probe), b.H, b.internal_dim)
    states = []
    for f in sorted(glob.glob(f"{root_l}/*/*_ep*.npz")):
        drv, seed = Path(f).stem.split("_ep")
        rows = [json.loads(l) for l in open(Path(f).parent / "states.jsonl")]
        rows = [r for r in rows if r["driver"] == drv and r["seed"] == int(seed)]
        a = np.load(f)
        for j in range(min(len(rows), len(a["state"]))):
            states.append((a["front"][j], a["wrist"][j], a["state"][j], rows[j]["language"]))
    idx = np.linspace(0, len(states) - 1, N_STATES).round().astype(int)
    rng = np.random.default_rng(1)
    res = []
    for i in idx:
        front, wrist, state, lang = states[i]
        ctx = b.context({"observation/state": state, "observation/image": front, "observation/wrist_image": wrist,
                         "prompt": lang})
        Z = make_noise(rng, (b.H, b.internal_dim))
        X = b.denoise(ctx, Z)
        E = np.stack([b.to_env(x, ctx.state) for x in X])
        D = np.array([[mapper.predicted_motion(e[:H_EXEC])[ax] for ax in ("x", "y", "z")] for e in E])
        res.append((D, E[:, :H_EXEC, :6], Z))
        print(f"[noise_diversity] pi0_libero state {len(res)}/{N_STATES}", flush=True)
    return res


def score(res):
    out = {}
    for ci, (kind, s) in enumerate(CONDS):
        rows = []
        for D, V, Z in res:
            Ds, Vs, Zs = split(D), split(V), split(Z)
            ref, ref_v = Ds[0][:K_C], Vs[0][K_C:]
            test, tv, tz = (Ds[0][K_C:], Vs[0][K_C:], Zs[0][K_C:]) if ci == 0 else (Ds[ci], Vs[ci], Zs[ci])
            mu, cov = ref.mean(0), np.cov(ref.T) + 0.01 * np.eye(3)
            inv = np.linalg.inv(cov)
            maha = np.sqrt(np.einsum("ki,ij,kj->k", test - mu, inv, test - mu))
            c = test - test.mean(0)
            jerk = lambda v: np.abs(v[:, 2:] - 2 * v[:, 1:-1] + v[:, :-2]).mean()
            rows.append(dict(spread=float(np.linalg.svd(c, compute_uv=False)[0] / np.sqrt(len(c) - 1)),
                             maha=float(np.median(maha)), maha3=float((maha > 3).mean()),
                             shift_cm=float(np.linalg.norm(test.mean(0) - mu)), jerk=float(jerk(tv) / (jerk(ref_v) + 1e-9)),
                             sat=float((np.abs(tv) > 1).mean()), norm2=float((tz ** 2).mean()),
                             el2=float((np.abs(tz) > 2).mean())))
        out[f"{kind} x{s:g}"] = {k: float(np.median([r[k] for r in rows])) for k in rows[0]}
        out[f"{kind} x{s:g}"]["spread_ratio"] = float(np.median([r["spread"] for r in rows]) /
                                                      np.median([np.linalg.svd(split(D)[0][K_C:] - split(D)[0][K_C:].mean(0),
                                                                               compute_uv=False)[0] / np.sqrt(K_C - 1)
                                                                 for D, _, _ in res]))
    return out


def analyze(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C = {"pi0-LIBERO": "#257de0", "pi0-DROID": "#f47230", "pi0.5-DROID": "#00b894"}
    names = {"pi0_libero": "pi0-LIBERO", "pi0_droid": "pi0-DROID", "pi05_droid": "pi0.5-DROID"}
    R = {names[k]: json.load(open(root / f"ood_{k}.json")) for k in names if (root / f"ood_{k}.json").exists()}
    labels = [f"{k} x{s:g}" for k, s in CONDS]
    md = ["# noise_diversity-OOD: ordinary vs out-of-distribution noise", "",
          "OOD by the noise norm: |z|^2/n = s^2 (in-distribution 1 +- sqrt(2/n), i.e. +-0.08 for n = 320, +-0.035 for "
          "n = 1600). Per element, |z_i| > 2 sd holds for ~4.6 % of the entries of every ordinary sample (column el>2sd).",
          "", "Medians over 40 states; 16 samples per condition; reference = 16 other in-distribution samples at the same state.", ""]
    for n, r in R.items():
        md += [f"## {n}", "", "| condition | noise z^2/n | el > 2 sd | spread cm | spread / in | Mahalanobis | share > 3 | "
               "mean shift cm | jerk / in | saturated |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for lab in labels:
            e = r[lab]
            md.append(f"| {lab} | {e['norm2']:.2f} | {e['el2']:.1%} | {e['spread']:.2f} | {e['spread_ratio']:.2f} | "
                      f"{e['maha']:.1f} | {e['maha3']:.0%} | {e['shift_cm']:.2f} | {e['jerk']:.2f} | {e['sat']:.1%} |")
        md.append("")
    (root / "report" / "summary_ood.md").write_text("\n".join(md) + "\n")
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#cccccc", "axes.labelcolor": "#666666",
                         "xtick.color": "#666666", "ytick.color": "#666666"})
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.9))
    inflate = [l for l in labels if l.startswith(("in ", "inflate"))]
    shift = ["in x1"] + [l for l in labels if l.startswith("shift")]
    panels = (("spread_ratio", "Spread vs ordinary noise (×)", False), ("maha", "Distance from pi0's own action cloud\n(median Mahalanobis)", True),
              ("jerk", "Jerkiness vs ordinary noise (×)", False), ("sat", "Actions beyond the limit (share)", False))
    for a, (key, title, logy) in zip(ax, panels):
        for n, r in R.items():
            for labs, ls, mk in ((inflate, "-", "o"), (shift, "--", "s")):
                x = [r[l]["norm2"] for l in labs]
                a.plot(x, [r[l][key] for l in labs], ls=ls, marker=mk, color=C[n], lw=1.8, ms=5,
                       label=f"{n} {'inflate' if ls == '-' else 'shift'}")
        a.axvspan(0.8, 1.2, color="#eeeeee", zorder=0)
        a.set_xlabel("noise |z|²/n  (grey: ordinary noise)")
        a.set_title(title, loc="left", fontsize=9.5, color="#191919")
        if logy:
            a.set_yscale("log")
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.grid(color="#eeeeee")
    ax[0].legend(frameon=False, fontsize=7)
    fig.text(0.01, 0.01, "inflate = s·z (solid, circles); shift = z + fixed offset with the same norm (dashed, squares). "
             "40 states per model, open loop, 8 steps.", fontsize=7.5, color="#666666")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(root / "report" / "fig_ood.png", dpi=140)
    print("\n".join(md))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model")
    p.add_argument("--out", required=True)
    p.add_argument("--analyze", action="store_true")
    p.add_argument("--probe", default="rid/assets/pi0_libero_mapper.json")
    p.add_argument("--libero-root", default="runs/noise_action_map/jacobian/collect")
    a = p.parse_args()
    root = Path(a.out)
    if a.analyze:
        return analyze(root)
    if a.model == "pi0_libero":
        res = run_libero(str(PI0_LIBERO), a.probe, a.libero_root)
    else:
        res = run_droid(a.model, str(DROID / a.model), root)
    json.dump(score(res), open(root / f"ood_{a.model}.json", "w"), indent=2)
    print(f"[noise_diversity] DONE {a.model}", flush=True)


if __name__ == "__main__":
    main()
