"""jacobian part 1: is the noise -> action map diagonal (= equivalent to an action residual) everywhere, or does it
couple dims / time steps near contact, bottlenecks and decision points?

Input: jacobian collect root (J_small h=0.5, J_big h=2.0; inputs noise rows 0-9 x dims 0-6, outputs action rows
0-15 x dims 0-6, pi0's normalized internal action space). Per state:
  dim_diag    share of |J|^2 on matching dims (noise dim d -> action dim d); 1 = no cross-dim coupling
  xyz_diag    the same inside the translation block only
  grip_cross  |J(non-gripper noise -> gripper action)| / |J(gripper noise -> gripper action)|
  same_row    share of |J|^2 where action row == noise row; near2 = within +-2 rows; far5 = action row >= noise
              row + 5 (does noise at step k shape step k+5?)
  gain        |J|_F (how much the chunk moves per unit noise)
  nonlin      |J_big - J_small| / |J_small|   (0 = linear up to 2 sigma)
  eff_rank    participation ratio of J's singular values (number of independent directions noise can steer)
Split by phase (trigger.phase), by hand-object distance, and by whether pi0's samples there hold a real choice
(decision point). Also the correlation of each metric with the sample spread.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from rid.mapper import NoiseMapper, calibrate
from experiments.noise_action_map.jacobian.trigger import features, geometry, phase

R_IN, R_OUT, DIMS = 10, 16, 7


def metrics(Js, Jb):
    J = Js.astype(np.float32).reshape(R_IN, DIMS, R_OUT, DIMS)       # [r_in, d_in, r_out, d_out]
    E = J ** 2
    tot = E.sum()
    Md = E.sum((0, 2))                                               # [d_in, d_out]
    T = E.sum((1, 3))                                                # [r_in, r_out]
    ri, ro = np.meshgrid(np.arange(R_IN), np.arange(R_OUT), indexing="ij")
    grip_own = np.sqrt(Md[6, 6])
    sv = np.linalg.svd(Js.astype(np.float32).reshape(R_IN * DIMS, R_OUT * DIMS), compute_uv=False)
    return dict(dim_diag=float(np.trace(Md) / tot), xyz_diag=float(np.trace(Md[:3, :3]) / Md[:3, :3].sum()),
                grip_cross=float(np.sqrt(Md[:6, 6].sum()) / (grip_own + 1e-6)),
                same_row=float(T[ri == ro].sum() / tot), near2=float(T[np.abs(ri - ro) <= 2].sum() / tot),
                far5=float(T[ro >= ri + 5].sum() / tot), gain=float(np.sqrt(tot)),
                nonlin=float(np.linalg.norm(Jb.astype(np.float32) - Js.astype(np.float32)) / np.sqrt(tot)),
                eff_rank=float(sv.sum() ** 2 / (sv ** 2).sum()), dimmat=(Md / tot).tolist())


def load(root):
    out = []
    for tdir in sorted(Path(root).glob("*_*")):
        if not (tdir / "states.jsonl").exists():
            continue
        states = [json.loads(l) for l in open(tdir / "states.jsonl")]
        by_ep = defaultdict(list)
        for s in states:
            by_ep[(s["driver"], s["seed"])].append(s)
        for (driver, seed), sts in by_ep.items():
            f = tdir / f"{driver}_ep{seed}.npz"
            if f.exists():
                a = np.load(f)
                out.append((sts[:len(a["J_small"])], a["actions"], a["J_small"], a["J_big"]))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--out", default="", help="default: --root")
    p.add_argument("--probe", required=True)
    args = p.parse_args()
    mapper = NoiseMapper(calibrate(args.probe), 50, 32)
    rows = []
    for sts, A, Js, Jb in load(args.root):
        obj_z0, was = None, False
        for i, s in enumerate(sts):
            hand, obj, cont, holding = geometry(s)
            obj_z0 = obj[2] if obj_z0 is None else obj_z0
            s["_obj_z0"], s["_was_holding"] = obj_z0, was
            was = was or holding
            f, _ = features(mapper, A[i])
            d_obj = float(np.linalg.norm(obj - hand))
            d_cont = float(np.linalg.norm((cont - hand)[:2])) if cont is not None else float("nan")
            rows.append(dict(task=s["task"], driver=s["driver"], seed=s["seed"], t=s["t"], phase=phase(s, A[i]),
                             d_obj=d_obj, d_cont=d_cont, contact=bool(d_obj < 5.0 or holding and d_cont < 8.0),
                             **f, **metrics(Js[i], Jb[i])))
    root = Path(args.out or args.root)
    root.mkdir(parents=True, exist_ok=True)
    with open(root / "jacobian_states.jsonl", "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    keys = ("dim_diag", "xyz_diag", "grip_cross", "same_row", "near2", "far5", "gain", "nonlin", "eff_rank", "spread")
    med = lambda v: float(np.median(v)) if len(v) else float("nan")
    head = "| group | states | " + " | ".join(keys) + " |"
    sep = "|---|---:|" + "---:|" * len(keys)
    line = lambda name, rs: f"| {name} | {len(rs)} | " + " | ".join(f"{med([r[k] for r in rs]):.2f}" for k in keys) + " |"
    md = [f"# jacobian, part 1: noise -> action Jacobian by phase ({len(rows)} states)", "",
          "Medians. dim_diag / xyz_diag: share of the response on the matching action dim (1 = diagonal). "
          "same_row / near2 / far5: share on the same time step / within +-2 / >= 5 steps later. "
          "nonlin: |J(h=2) - J(h=0.5)| / |J(h=0.5)|. eff_rank of the 70x112 Jacobian.", "",
          "## By phase", "", head, sep, line("all", rows)]
    for ph in ("free", "near_obj", "grasp", "carry", "place", "after"):
        rs = [r for r in rows if r["phase"] == ph]
        if rs:
            md.append(line(ph, rs))
    md += ["", "## Contact / bottleneck (hand < 5 cm from the object, or holding within 8 cm of the container) and "
               "decision points (pi0's samples hold a real choice)", "", head, sep]
    for name, sel in (("contact", lambda r: r["contact"]), ("no contact", lambda r: not r["contact"]),
                      ("decision point", lambda r: r["choice"]), ("no choice", lambda r: not r["choice"]),
                      ("bimodal > 2", lambda r: r["bimodal"] > 2)):
        rs = [r for r in rows if sel(r)]
        if rs:
            md.append(line(name, rs))
    md += ["", "## By hand-object distance (not holding)", "", head, sep]
    for lo, hi in ((0, 3), (3, 6), (6, 10), (10, 20), (20, 1e9)):
        rs = [r for r in rows if r["phase"] in ("free", "near_obj", "grasp") and lo <= r["d_obj"] < hi]
        if rs:
            md.append(line(f"{lo}-{hi if hi < 1e9 else 'inf'} cm", rs))
    dm = defaultdict(list)
    for r in rows:
        dm["contact" if r["contact"] else "free-space"].append(np.asarray(r["dimmat"]))
    names = ("x", "y", "z", "rx", "ry", "rz", "g")
    for k, v in dm.items():
        M = np.mean(v, 0)
        M = M / np.sqrt(np.outer(np.diag(M), np.ones(7)) * np.outer(np.ones(7), np.diag(M)) + 1e-12)
        md += ["", f"## Cross-dim coupling, {k} (energy normalised by the two diagonal entries; rows = noise dim)", "",
               "| noise \\ action | " + " | ".join(names) + " |", "|---|" + "---:|" * 7]
        md += [f"| {names[i]} | " + " | ".join(f"{M[i, j]:.2f}" for j in range(7)) + " |" for i in range(7)]
    rk = lambda x: np.argsort(np.argsort(x))
    sp = np.array([r["spread"] for r in rows])
    md += ["", "## Spearman with the sample spread", "",
           " | ".join(f"{k} {np.corrcoef(rk(sp), rk(np.array([r[k] for r in rows])))[0, 1]:+.2f}" for k in keys[:-1])]
    (root / "jacobian_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
