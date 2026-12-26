"""prompt_steering E (offline): can the inverted noise z* be reused for later chunks without asking Astra again?

Input: chunks_ep*.npz from invert_demo.py (one 8-step chunk per row, consecutive along each episode).
For chunk i: z*_i = inv(a*_i | obs_i), zc_i = inv(base_i | obs_i), offset dz_i = z*_i - zc_i.
For a later chunk j = i + k (k = lag, 0 = fresh reference) decode at obs_j with the task prompt:
  base         z0_j                      (pi0 alone, no correction)
  reuse_z      z*_i                      (keep the same noise)
  reuse_z_eps  z*_i + 0.3 eps (4 draws)  (same noise + small jitter; spread = uncertainty signal)
  off_z0       z0_j + dz_i               (carry only the noise offset onto fresh noise)
  off_zc       zc_j + dz_i               (carry the offset onto the inversion of pi0's own chunk)
  act_reuse    base_j + (a*_i - base_i)  (action-space analogue: reuse the action residual)
Target: Astra's own corrected chunk at j, a*_j. Scored on retention / err (8-step displacement, cm) and
gripper. Split by whether Astra's direction at j equals the one at i (same plan) or changed.
Uncertainty: sd of the 4 jittered decodes; does it predict when reuse fails?
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from rid.pi0_libero import Pi0LiberoBackend
from rid.mapper import NoiseMapper, calibrate

LAGS = (0, 1, 2, 4)
METHODS = ("base", "reuse_z", "reuse_z_eps", "off_z0", "off_zc", "act_reuse")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--probe", required=True)
    p.add_argument("--chunks", required=True, help="comma-separated run dirs containing */chunks_ep*.npz")
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--num-steps", type=int, default=10)
    p.add_argument("--method", default="perstep_fp")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sim-python", default="")  # launcher compatibility
    return p.parse_args(sys.argv[1:] if argv is None else argv)


class Runner:
    def __init__(self, args):
        self.args = args
        self.b = Pi0LiberoBackend(args.checkpoint, args.batch, args.num_steps)
        self.mapper = NoiseMapper(calibrate(args.probe), self.b.H, self.b.internal_dim)
        self.rng = np.random.default_rng(args.seed)

    def disp(self, A, n):
        return np.asarray([[m["x"], m["y"], m["z"]] for m in (self.mapper.predicted_motion(a[:n]) for a in A)])

    def ctx(self, ep, i):
        return self.b.context({"observation/state": ep["state"][i], "observation/image": ep["front"][i],
                               "observation/wrist_image": ep["wrist"][i], "prompt": ep["prompt"]})

    def episode(self, ep):
        b = self.b
        T = len(ep["n"])
        zc, zs = np.zeros_like(ep["z0"]), np.zeros_like(ep["z0"])
        for i in range(T):  # contexts are rebuilt per chunk rather than cached (GPU memory)
            ci = self.ctx(ep, i)
            X0 = b.denoise(ci, ep["z0"][i][None])[0]
            Xs = X0.copy()
            Xs[:, :7] = b.to_internal(ep["a_star"][i], ep["state"][i])[:, :7]
            zc[i], zs[i] = b.invert(ci, np.stack([X0, Xs]), self.args.method)
        dz = zs - zc
        rows = []
        for j in range(T):
            n, state = int(ep["n"][j]), ep["state"][j]
            cj = self.ctx(ep, j)
            d_base = self.disp([ep["base"][j]], n)[0]
            want = self.disp([ep["a_star"][j]], n)[0] - d_base
            wn = float(want @ want)
            g_want = int(np.sign(ep["a_star"][j][:n, 6].mean()))
            for k in LAGS:
                i = j - k
                if i < 0:
                    continue
                eps = b.sample_noise(self.rng, 4)
                Z = np.stack([ep["z0"][j], zs[i], ep["z0"][j] + dz[i], zc[j] + dz[i]] + [zs[i] + 0.3 * e for e in eps])
                A = np.stack([b.to_env(x, state) for x in b.denoise(cj, Z)])
                act = ep["base"][j] + (ep["a_star"][i] - ep["base"][i])
                act[:, 6] = ep["a_star"][i][:, 6]
                D = self.disp(list(A) + [act], n) - d_base
                Gs = np.sign(np.concatenate([A[:, :n, 6], act[None, :n, 6]]).mean(1))
                idx = {"base": [0], "reuse_z": [1], "off_z0": [2], "off_zc": [3], "reuse_z_eps": [4, 5, 6, 7],
                       "act_reuse": [8]}
                r = dict(j=j, k=k, t=int(ep["t"][j]), want_cm=float(np.sqrt(wn)),
                         same_plan=bool(np.allclose(ep["u"][i], ep["u"][j]) and ep["grip"][i] == ep["grip"][j]),
                         spread_cm=float(D[4:8].std(0).mean()),
                         dz_cos=float(np.sum(dz[i] * dz[j]) / (np.linalg.norm(dz[i]) * np.linalg.norm(dz[j]) + 1e-9)),
                         m={})
                for name, ii in idx.items():
                    m = dict(err_cm=float(np.mean([np.linalg.norm(D[q] - want) for q in ii])),
                             grip_ok=float(np.mean([Gs[q] == g_want for q in ii])))
                    if wn > 0.25:
                        m["retention"] = float(np.mean([D[q] @ want / wn for q in ii]))
                    r["m"][name] = m
                rows.append(r)
        return rows


def summarize(out, rows):
    med = lambda xs: float(np.median(xs)) if len(xs) else float("nan")
    md = ["# prompt_steering E: reuse the inverted noise z* for later chunks?", "",
          "Target = Astra's own corrected chunk at the later chunk. retention 1 = full correction, 0 = pi0 alone. "
          "Cells: median retention / median err cm (chunks with correction > 0.5 cm), gripper ok.", ""]
    res = {}
    for split, sel in (("all", lambda r: True), ("same plan (Astra direction unchanged)", lambda r: r["same_plan"]),
                       ("plan changed", lambda r: not r["same_plan"])):
        md += [f"## {split}", "", "| lag k | pairs | " + " | ".join(METHODS) + " |", "|---:|---:|" + "---|" * len(METHODS)]
        for k in LAGS:
            rs = [r for r in rows if r["k"] == k and sel(r)]
            if not rs:
                continue
            cells = []
            for name in METHODS:
                ms = [r["m"][name] for r in rs]
                ret = [m["retention"] for m in ms if "retention" in m]
                cells.append(f"{med(ret):.2f} / {med([m['err_cm'] for m in ms]):.2f} / {np.mean([m['grip_ok'] for m in ms]):.0%}")
                res[f"{split}|k{k}|{name}"] = dict(n=len(rs), retention=med(ret), err=med([m["err_cm"] for m in ms]))
            md.append(f"| {k} | {len(rs)} | " + " | ".join(cells) + " |")
        md.append("")
    md += ["## Noise offset similarity and the uncertainty signal", "",
           "dz_cos: cosine between the noise offsets dz_i and dz_j (1 = the same correction lives in the same noise "
           "direction). spread: sd (cm) of 4 decodes of z*_i + 0.3 eps at obs_j. corr: Spearman between spread and "
           "the reuse_z error.", "", "| lag k | dz_cos same plan | dz_cos changed | spread median | corr(spread, err) |",
           "|---:|---:|---:|---:|---:|"]
    for k in LAGS:
        rs = [r for r in rows if r["k"] == k]
        if not rs:
            continue
        sp = np.array([r["spread_cm"] for r in rs])
        er = np.array([r["m"]["reuse_z"]["err_cm"] for r in rs])
        rank = lambda x: np.argsort(np.argsort(x))
        corr = float(np.corrcoef(rank(sp), rank(er))[0, 1]) if len(rs) > 3 else float("nan")
        md.append(f"| {k} | {med([r['dz_cos'] for r in rs if r['same_plan']]):.2f} | "
                  f"{med([r['dz_cos'] for r in rs if not r['same_plan']]):.2f} | {med(sp):.2f} | {corr:+.2f} |")
        res[f"k{k}|spread_corr"] = corr
    (out / "summary.md").write_text("\n".join(md) + "\n")
    (out / "summary.json").write_text(json.dumps(res, indent=2) + "\n")


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(f for d in args.chunks.split(",") if d for f in Path(d).expanduser().glob("*/chunks_ep*.npz"))
    if not files:
        raise FileNotFoundError(f"no chunks_ep*.npz under {args.chunks}")
    run = Runner(args)
    rows, t0 = [], time.monotonic()
    for f in files:
        a = np.load(f)
        ep = {k: a[k] for k in ("front", "wrist", "state", "z0", "base", "a_star", "u", "grip", "n", "t")}
        ep["prompt"] = str(a["prompt"])
        rs = run.episode(ep)
        for r in rs:
            r["file"] = str(f)
        rows += rs
        with open(out / "pairs.jsonl", "a") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in rs)
        print(f"[prompt_steering] {f}: {len(ep['n'])} chunks, {len(rs)} pairs, {time.monotonic() - t0:.0f}s", flush=True)
        summarize(out, rows)
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
