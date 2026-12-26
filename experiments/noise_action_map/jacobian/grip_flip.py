"""jacobian follow-up (2026-12-19): gripper cross-coupling counted as flips, not as a norm ratio.

`grip_cross` in analyze.py (|J(non-gripper noise -> gripper)| / |J(gripper noise -> gripper)|, median 2.37) is
misleading: the gripper column of J is almost all zeros with rare large jumps (a switch), so its norm is a floor that
is about the same for every input dim, and six equal floors give sqrt(6) ~ 2.45. Here instead:
  flip share   fraction of states where pushing noise dim d (rows 0-9, by h) changes some gripper action of rows 0-15
               by more than THR * h (|J| > THR), for h = 0.5 and 2.0
  g -> arm     norm of J(gripper noise -> arm dims 0-5) / norm of the arm's own diagonal J(d -> d), d = 0-5
Usage: python -m experiments.noise_action_map.jacobian.grip_flip --root runs/noise_action_map/jacobian/collect --out results/noise_action_map/jacobian/collect
"""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.noise_action_map.jacobian.analyze import load

R_IN, DIMS, R_OUT, THR = 10, 7, 16, 0.2
NAMES = "x y z rx ry rz g".split()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    root, out = Path(a.root), Path(a.out)
    meta = [json.loads(l) for l in open(root / "jacobian_states.jsonl")]
    Js, Jb = [], []
    for _, _, js, jb in load(root):
        Js += [j.astype(np.float32).reshape(R_IN, DIMS, R_OUT, DIMS) for j in js]
        Jb += [j.astype(np.float32).reshape(R_IN, DIMS, R_OUT, DIMS) for j in jb]
    assert len(Js) == len(meta), (len(Js), len(meta))
    phase = np.array([m["phase"] for m in meta])
    choice = np.array([bool(m["choice"]) for m in meta])
    groups = [("all", np.ones(len(meta), bool)), ("free space", phase == "free"), ("grasp", phase == "grasp"),
              ("decision point", choice)]
    col = np.stack(Js)[..., 6]
    L = ["# jacobian follow-up: gripper cross-coupling as flips\n", __doc__.split("Usage")[0].strip(), "",
         f"Gripper column of J (h = 0.5), all states: median abs {np.median(np.abs(col)):.4f}, "
         f"share exactly 0 {np.mean(col == 0):.2f}, max {np.abs(col).max():.2f} "
         f"(arm x -> x: median abs {np.median(np.abs(np.stack(Js)[:, :, 0, :, 0])):.4f}).", "",
         "| push h | group | states | " + " | ".join(f"flip from {n}" for n in NAMES) + " | g noise -> arm / arm diag |",
         "|---|---|---:|" + "---:|" * (len(NAMES) + 1)]
    S = {}
    for h, J in ((0.5, Js), (2.0, Jb)):
        for lab, m in groups:
            idx = np.where(m)[0]
            flips = np.mean([np.abs(J[k][:, :, :, 6]).max(axis=(0, 2)) > THR for k in idx], axis=0)
            ratio = []
            for k in idx:
                E = (J[k] ** 2).sum((0, 2))
                ratio.append(np.sqrt(E[6, :6].sum()) / np.sqrt(np.trace(E[:6, :6])))
            S[f"h{h}_{lab}"] = dict(n=int(len(idx)), flip=dict(zip(NAMES, map(float, flips))),
                                    g_to_arm=float(np.median(ratio)))
            L.append(f"| {h} | {lab} | {len(idx)} | " + " | ".join(f"{f:.2f}" for f in flips) +
                     f" | {np.median(ratio):.2f} |")
    out.mkdir(parents=True, exist_ok=True)
    (out / "grip_flip.md").write_text("\n".join(L) + "\n")
    (out / "grip_flip.json").write_text(json.dumps(S, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
