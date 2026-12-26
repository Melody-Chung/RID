"""scene_change analysis (CPU): python -m experiments.noise_action_map.scene_change.analyze --run runs/noise_action_map/scene_change/full --out runs/noise_action_map/scene_change/report"""

import argparse
import json
from pathlib import Path

import numpy as np

from rid.metrics import motion_metrics
from experiments.noise_action_map.scene_change.collect import CONDS

NAME = dict(clean="as trained", light="darker, light moved", camera="camera moved", clutter="4 more objects")
unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    D = np.load(run / "scene.npz")
    dirs, seed, n, chk = [str(x) for x in D["dirs"]], D["seed"], len(D["seed"]), json.loads(str(D["checks"]))
    T = unit(D["templates"].reshape(len(dirs), -1).astype(np.float64))
    succ = [json.loads(x) for x in open(run / "success.jsonl")]
    R, per = {}, {}
    for c in CONDS:
        dz = D[f"{c}_dz"].astype(np.float64)
        cos = unit(dz.reshape(n, len(dirs), -1)) @ T.T
        m1 = cos.argmax(-1) == np.arange(len(dirs))
        hit = np.array([[motion_metrics(dirs[j % 14], D[f"{c}_tr"][i, j], D[f"{c}_rot"][i, j], D[f"{c}_grip"][i, j])["hit"] for j in range(28)] for i in range(n)])
        ax = np.array([np.eye(3)["xyz".index(d[1])] * (1 if d[0] == "+" else -1) for d in dirs[:6]])
        cm = 100 * np.einsum("njk,jk->nj", D[f"{c}_tr"][:, :6], ax)
        cmd = 100 * np.einsum("njk,jk->nj", D[f"{c}_tr"][:, 14:20], ax)
        per[c] = dict(m1=m1.mean(1), m2=hit[:, :14].mean(1), direct=hit[:, 14:].mean(1))
        shift = 100 * np.linalg.norm(D[f"{c}_end"] - D["clean_end"], axis=1)
        s = {x["seed"]: x["success"] for x in succ if x["cond"] == c}
        R[c] = dict(m1=float(m1.mean()), m2=float(hit[:, :14].mean()), direct=float(hit[:, 14:].mean()), cos_own=float(np.median(np.diagonal(cos, axis1=1, axis2=2))),
                    push_ratio=float(np.median(cm) / np.median(cmd)), shift_cm=float(np.median(shift)), other_cm=float(100 * np.median(D[f"{c}_other"])),
                    recon=float(np.median(D[f"{c}_recon"])), success=int(sum(s.values())), n_success=len(s), per_dir_m1={d: float(v) for d, v in zip(dirs, m1.mean(0))},
                    per_dir_m2={d: float(v) for d, v in zip(dirs, hit[:, :14].mean(0))})
    rng, eps = np.random.default_rng(0), np.unique(seed)
    for c in CONDS[1:]:
        for k in ("m1", "m2"):
            d = per[c][k] - per["clean"][k]
            by = [d[seed == e] for e in eps]
            bs = [np.concatenate([by[j] for j in rng.integers(len(eps), size=len(eps))]).mean() for _ in range(5000)]
            R[c][k + "_diff"] = [float(d.mean()), *np.percentile(bs, [2.5, 97.5]).tolist()]
        ci = [R[c][k + "_diff"] for k in ("m1", "m2")]
        R[c]["verdict"] = "holds" if all(x[1] > -.10 for x in ci) else "breaks" if any(x[2] < -.10 for x in ci) else "not decided"
    json.dump(dict(n_states=n, n_episodes=len(eps), checks=chk, conditions=R), open(out / "scene_change.json", "w"), indent=1)
    L = ["# scene_change: the noise map under new lighting, a moved camera and distractors", "",
         f"pi0-LIBERO, libero_goal 0, {n} held-out states of {len(eps)} episodes; templates from direction_templates (clean pictures, other initial states). Checks: {chk}", "",
         "| scene | 14 directions told apart (chance 0.07) | template push moves the right way | same offset on the actions | push size, noise / action | cos to own template | pi0's own move changes by | (another noise: ) | pi0 alone succeeds |", "|---|" + "---:|" * 8]
    for c in CONDS:
        r = R[c]
        L.append(f"| {NAME[c]} | {r['m1']:.3f} | {r['m2']:.3f} | {r['direct']:.3f} | {r['push_ratio']:.2f} | {r['cos_own']:.2f} | {r['shift_cm']:.2f} cm | {r['other_cm']:.2f} cm | {r['success']}/{r['n_success']} |")
    L += ["", "| scene | told apart, change from clean [95 %] | right way, change from clean [95 %] | rule |", "|---|---:|---:|---|"]
    for c in CONDS[1:]:
        f = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"
        L.append(f"| {NAME[c]} | {f(R[c]['m1_diff'])} | {f(R[c]['m2_diff'])} | **{R[c]['verdict']}** |")
    L += ["", "Rule (DESIGN.md): holds if both intervals stay above -0.10; breaks if one lies fully below. Intervals: paired bootstrap over episodes.", "",
          "| direction | " + " | ".join(f"{NAME[c]}: apart / right way" for c in CONDS) + " |", "|---|" + "---:|" * 4]
    L += [f"| {d} | " + " | ".join(f"{R[c]['per_dir_m1'][d]:.2f} / {R[c]['per_dir_m2'][d]:.2f}" for c in CONDS) + " |" for d in dirs]
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
