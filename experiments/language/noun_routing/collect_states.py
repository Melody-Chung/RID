"""noun_routing states: a model-free scripted path per init state, so pi0 and pi0.5 see the same observations.

Stages (gripper open, orientation held), above the centroid of the graspable objects (cm over their median base
height): init; hover_hi (+15); hover_lo (+8); low (+3). At each stage: policy observation, hand position, object positions, and the
objects projected into the agentview camera (robosuite convention; diagnose.py maps it to the policy image, which is
the raw image flipped on both axes, after checking grounding_check.png).
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from rid.probe import Simulator, policy_obs
from experiments.language.grasp_words.grasp import Scripted

CONTAINERS = ("basket", "tray", "plate", "bowl")
STAGES = ("init", "hover_hi", "hover_lo", "low")


def noun(body):
    return body.rsplit("_", 1)[0].replace("_", " ")


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--sim-python", required=True)
    p.add_argument("--checkpoint", default="", help="ignored (passed by launch)")
    p.add_argument("--out", required=True)
    p.add_argument("--suite", default="libero_90")
    p.add_argument("--task-ids", default="58,46")
    p.add_argument("--seeds", default="100-109")
    p.add_argument("--max-t", type=int, default=400)
    a = p.parse_args(argv)
    a.task_list = [int(x) for x in a.task_ids.split(",")]
    lo, _, hi = a.seeds.partition("-")
    a.seed_list = list(range(int(lo), int(hi or lo) + 1))
    return a


def scene(env):
    s = env.call("scene")
    bodies = {k: np.asarray(v, np.float64) for k, v in s["bodies"].items()}
    return bodies, s["objects_of_interest"]


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "states.npz").exists():
        raise SystemExit(f"{out}/states.npz exists; use a new --out")
    images, wrists, states, meta = [], [], [], []
    for task in args.task_list:
        sim_args = SimpleNamespace(sim_python=args.sim_python, suite=args.suite, task_id=task, max_t=args.max_t)
        tdir = out / f"{args.suite}_{task}"
        tdir.mkdir(exist_ok=True)
        env = Simulator(sim_args, tdir)
        try:
            lang = env.info["language"]
            for seed in args.seed_list:
                obs = env.call("episode", seed)
                bodies, interest = scene(env)
                items = [k for k in bodies if not any(c in k for c in CONTAINERS)]
                pts = np.stack([bodies[k] for k in items])
                c, z0 = pts[:, :2].mean(0), np.median(pts[:, 2])
                script = Scripted(env)
                targets = {"init": None, "hover_hi": np.r_[c, z0 + 0.15], "hover_lo": np.r_[c, z0 + 0.08],
                           "low": np.r_[c, z0 + 0.03]}
                for stage in STAGES:
                    reached = True
                    if targets[stage] is not None:
                        reached = script.goto(stage, targets[stage], None, -1.0, tol=0.01, max_steps=120)
                        obs = script.obs if script.obs is not None else obs
                    bodies, _ = scene(env)
                    world = np.stack([bodies[k] for k in items])
                    pix = np.asarray(env.call("project", world, "agentview", 224))
                    po = policy_obs(obs, lang)
                    images.append(po["observation/image"])
                    wrists.append(po["observation/wrist_image"])
                    states.append(po["observation/state"])
                    meta.append(dict(task=task, seed=seed, stage=stage, language=lang, items=items,
                                     target=interest[0], nouns=[noun(k) for k in items],
                                     target_noun=noun(interest[0]), reached=bool(reached),
                                     hand_cm=(np.asarray(obs["robot0_eef_pos"]) * 100).tolist(),
                                     objects_cm=(world * 100).tolist(), pix_raw=pix.tolist(),
                                     # policy image = raw flipped on both axes; robosuite's projection is already
                                     # flipped vertically, so only the columns flip (checked in grounding_check.png)
                                     pix=np.stack([pix[:, 0], 223 - pix[:, 1]], 1).tolist()))
                    print(f"[noun_routing] task={task} seed={seed} stage={stage} reached={reached} "
                          f"hand={np.round(np.asarray(obs['robot0_eef_pos']) * 100, 1)}", flush=True)
        finally:
            env.close()
    np.savez_compressed(out / "states.npz", image=np.stack(images), wrist=np.stack(wrists),
                        state=np.stack(states), meta_json=json.dumps(meta))
    check_figure(out, np.stack(images), meta)
    print(f"[noun_routing] wrote {len(meta)} states to {out / 'states.npz'}")


def check_figure(out, images, meta):
    """Projected objects (policy-image convention) drawn on the first seed's stages of each task."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tasks = sorted({m["task"] for m in meta})
    pick = [[i for i, m in enumerate(meta) if m["task"] == t and m["seed"] == meta[0]["seed"]] for t in tasks]
    ncol = max(len(p) for p in pick)
    fig, axes = plt.subplots(len(tasks), ncol, figsize=(2.6 * ncol, 2.8 * len(tasks)), squeeze=False)
    for r, row in enumerate(pick):
        for c, i in enumerate(row):
            pix, ax = np.asarray(meta[i]["pix"]), axes[r, c]
            ax.imshow(images[i])
            ax.scatter(pix[:, 1], pix[:, 0], s=18, c="red")
            for k, n in enumerate(meta[i]["nouns"]):
                ax.text(pix[k, 1], pix[k, 0], n, color="yellow", fontsize=6)
            ax.set_title(f"{meta[i]['task']}/{meta[i]['stage']}", fontsize=7)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "grounding_check.png", dpi=110)


if __name__ == "__main__":
    main()
