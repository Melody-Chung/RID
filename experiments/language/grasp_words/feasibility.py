"""grasp_words Phase 0c: can the robot do top / lateral / side grasps in LIBERO at all? (scripted, no policy)

For each task, init state (--seeds) and mode, a pure P-controller on the end-effector pose (grasp.run_scripted)
grasps the task's target object and lifts it. Measured per episode:
  lifted       target raised > 5 cm and within 8 cm of the hand after the lift
  pushed       horizontal displacement of the target between the start and the close command (cm)
  reached      which waypoints the controller reached (failures = joint limits / collisions / tracking)
  classifier   grasp.classify on the recorded trajectory: does it recover the scripted mode?
The model checkpoint is not loaded (the launcher's --checkpoint is accepted and ignored).
Outputs: summary.md, summary.json, episodes.jsonl, <suite>_<task>/<mode>_ep<seed>.npz (+ GIFs).
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np

from rid.probe import Simulator
from rid.recording import _write_video
from experiments.language.grasp_words import grasp as G


def seed_list(s):
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",") if x]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default="")
    p.add_argument("--sim-python", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--suite", default="libero_90")
    p.add_argument("--task-ids", default="46,58")
    p.add_argument("--seeds", default="100-109")
    p.add_argument("--modes", default="top,lateral,side")
    p.add_argument("--gifs", type=int, default=2, help="GIFs for the first N seeds of every mode")
    p.add_argument("--below-top", type=float, default=2.5, help="top / lateral grasp height: cm below the object top")
    p.add_argument("--max-t", type=int, default=400)
    args = p.parse_args(sys.argv[1:] if argv is None else argv)
    args.task_list = [int(x) for x in args.task_ids.split(",") if x]
    args.seed_list = seed_list(args.seeds)
    args.mode_list = [m for m in args.modes.split(",") if m]
    return args


def parse_mode(mode):
    """'side75@back' -> ('side', 75.0, ('back',)); 'lateral' -> ('lateral', 90.0, grasp.DIRECTIONS)."""
    name, _, direction = mode.partition("@")
    base = name.rstrip("0123456789")
    return base, float(name[len(base):] or 90), ((direction,) if direction else G.DIRECTIONS)


def robot_base_xy(env):
    pts = [g["pos"] for g in env.call("geoms", ["robot0_link0"])]
    return np.mean(pts, 0)[:2] * 100 if pts else np.array([-51.0, 0.0])


def episode(env, task, mode, seed, frames, tdir, below_top=2.5):
    obs = env.call("episode", seed)
    scene = env.call("scene")
    names = [k for k in scene["bodies"]]
    target = scene["objects_of_interest"][0]
    geom = G.object_geometry(env, names)
    calib = G.approach_calib(G.quat_to_mat(obs["robot0_eef_quat"]))
    snaps = [(0, scene["bodies"])]

    def cb(sc):
        if sc.t % 4 == 0 and sc.t > 0:
            snaps.append((sc.t, env.call("scene")["bodies"]))

    t0 = time.monotonic()
    base_mode, pitch, order = parse_mode(mode)
    sc, plan = G.run_scripted(env, base_mode, target, geom, robot_base_xy(env), obs0=obs, frames=frames,
                              callback=cb, pitch_deg=pitch, order=order, below_top=below_top)
    end = env.call("scene")["bodies"]
    snaps.append((sc.t, end))
    times = np.array([s[0] for s in snaps])

    def boxes_at(t):
        i = int(np.searchsorted(times, t, side="right")) - 1
        return G.object_boxes(snaps[max(i, 0)][1], geom)

    rows, acts = np.stack(sc.rows), np.stack(sc.actions)
    cls = G.classify(rows, acts[:, 6], boxes_at, calib)
    start, final = G.object_boxes(snaps[0][1], geom)[target], G.object_boxes(end, geom)[target]
    hand = rows[-1, :3] * 100
    lifted = bool(final["center"][2] - start["center"][2] > 5 and np.linalg.norm(final["center"] - hand) < 8)
    t_close = next((i for i, ph in enumerate(sc.phases) if ph == "close"), len(sc.phases) - 1)
    pushed = float(np.linalg.norm((boxes_at(t_close)[target]["center"] - start["center"])[:2]))
    rec = dict(task=task, mode=mode, seed=seed, target=target, lifted=lifted, pushed_cm=pushed, steps=sc.t,
               classify=cls, plan={k: v for k, v in plan.items() if k != "reached"},
               reached={d["phase"]: d["reached"] for d in plan["reached"]},
               unreached=[d for d in plan["reached"] if not d["reached"]], seconds=time.monotonic() - t0)
    np.savez_compressed(tdir / f"{mode}_ep{seed}.npz", rows=rows, actions=acts,
                        phases=np.array(sc.phases), calib=np.array(calib))
    if frames and sc.images:
        _write_video(str(tdir / f"{mode}_ep{seed}_{'lift' if lifted else 'fail'}_{cls['label']}.gif"),
                     [sc.images], fps=10)
    return rec


def summarize(records, args):
    md = ["# grasp_words Phase 0c: scripted grasp feasibility (no policy)", "",
          f"Suite {args.suite}, tasks {args.task_list}, seeds {args.seeds}. Classifier: side if tilt >= "
          f"{G.TILT_SIDE:.0f} deg, oblique if >= {G.TILT_OBLIQUE:.0f}, else lateral if entry height <= "
          f"{G.ENTRY_LATERAL:.0f} cm, else top.", "",
          "| task | mode | n | lifted | classifier labels | label = mode | tilt deg (median) | entry cm (median) "
          "| pushed cm (median, max) | unreached waypoints |",
          "|---:|---|---:|---:|---|---:|---:|---:|---|---|"]
    summary = {}
    for task in args.task_list:
        for mode in args.mode_list:
            rs = [r for r in records if r["task"] == task and r["mode"] == mode]
            if not rs:
                continue
            labels = Counter(r["classify"]["label"] for r in rs)
            tilt = [r["classify"]["tilt_deg"] for r in rs if r["classify"]["tilt_deg"] is not None]
            entry = [r["classify"]["entry_dz_cm"] for r in rs if r["classify"]["entry_dz_cm"] is not None]
            pushed = [r["pushed_cm"] for r in rs]
            unreached = Counter(d["phase"] for r in rs for d in r["unreached"])
            row = dict(n=len(rs), lifted=sum(r["lifted"] for r in rs), labels=dict(labels),
                       correct=sum(r["classify"]["label"] == parse_mode(mode)[0] for r in rs),
                       tilt=float(np.median(tilt)) if tilt else None, entry=float(np.median(entry)) if entry else None,
                       pushed_median=float(np.median(pushed)), pushed_max=float(np.max(pushed)),
                       unreached=dict(unreached))
            summary[f"{task}/{mode}"] = row
            fmt = lambda v: "-" if v is None else f"{v:.1f}"
            md.append(f"| {task} | {mode} | {row['n']} | {row['lifted']}/{row['n']} | "
                      f"{', '.join(f'{k} {v}' for k, v in labels.most_common())} | {row['correct']}/{row['n']} | "
                      f"{fmt(row['tilt'])} | {fmt(row['entry'])} | {row['pushed_median']:.1f}, {row['pushed_max']:.1f} | "
                      f"{', '.join(f'{k} x{v}' for k, v in unreached.items()) or '-'} |")
    return md, summary


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    records = []
    log = open(out / "episodes.jsonl", "a")
    for task in args.task_list:
        args.task_id = task
        tdir = out / f"{args.suite}_{task}"
        tdir.mkdir(exist_ok=True)
        env = Simulator(args, tdir)
        try:
            for mode in args.mode_list:
                for i, seed in enumerate(args.seed_list):
                    rec = episode(env, task, mode, seed, i < args.gifs, tdir, args.below_top)
                    records.append(rec)
                    log.write(json.dumps(rec) + "\n")
                    log.flush()
                    c = rec["classify"]
                    tilt = "-" if c["tilt_deg"] is None else f"{c['tilt_deg']:.0f}"
                    print(f"[grasp_words] task={task} mode={mode} seed={seed}: lifted={rec['lifted']} label={c['label']} "
                          f"tilt={tilt} pushed={rec['pushed_cm']:.1f}cm steps={rec['steps']} "
                          f"unreached={[d['phase'] for d in rec['unreached']]} {rec['seconds']:.0f}s", flush=True)
                md, summary = summarize(records, args)
                (out / "summary.md").write_text("\n".join(md) + "\n")
        finally:
            env.close()
    md, summary = summarize(records, args)
    (out / "summary.md").write_text("\n".join(md) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
