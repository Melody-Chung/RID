"""prompt_steering C (offline, no LLM, no simulator): which change gets Astra's correction out of pi0 most cleanly?

Input: chunks_ep*.npz saved by invert_demo.py (per 8-step chunk: front/wrist images, robot state, the task
prompt, pi0's noise z0 and chunk, Astra's corrected chunk a* = base + LEVEL*direction (+ gripper), u, grip).
Every method below produces an action chunk at the SAME observation. Scored on:
  retention   projection of (method - base) on (a* - base), 8-step hand displacement (1 = full correction)
  err         |displacement(method) - displacement(a*)| in cm
  grip ok     gripper action on the commanded side (chunks with a gripper command)
  typicality  invert the method's chunk under the ORIGINAL condition (task prompt + this observation):
              |z|^2/n and the action block (rows 0-9, dims 0-6); N(0, I) gives 1.0 for both.
              Low = a chunk pi0 itself would produce with ordinary noise.
Methods
  reference  base (pi0 alone), direct (a* itself = action residual)
  prompt     decode(z0 | c') for c' = sub-task "pick up the X", seen phrasing "pick up the X and place it in
             the basket", Astra's direction as words "move left and down and <task>"; and prompt CFG
             v_task + w (v_words - v_task)
  flow       guided sampling (pull pi0's predicted action toward a* inside the Euler loop, optionally only
             early and then let pi0 finish), SDEdit from a* (noise a* to t0, denoise with pi0)
  noise      direction_templates template push z0 + delta(u) (vlm_planner noise arm), best of 16 pi0 samples, z* + 0.3 eps,
             z* scaled to the typical norm, z0 + (z* - zc), z* clipped to +-2.5
Also: invert a* under each condition c' and report how typical z* is there (is there a c under which the
corrected chunk is in distribution?).
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from rid.pi0_libero import Pi0LiberoBackend
from rid.mapper import NoiseMapper, Segment, calibrate
from experiments.language.prompt_steering.flows import build_extra
from experiments.language.prompt_steering.invert_demo import zstats

WORDS = {0: ("forward", "backward"), 1: ("left", "right"), 2: ("up", "down")}   # world +x / +y / +z (assumed)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--probe", required=True)
    p.add_argument("--chunks", required=True, help="comma-separated run dirs containing */chunks_ep*.npz")
    p.add_argument("--out", required=True)
    p.add_argument("--object", default="ketchup")
    p.add_argument("--max-chunks", type=int, default=150)
    p.add_argument("--min-correction", type=float, default=0.5, help="cm; or any gripper command")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--num-steps", type=int, default=10)
    p.add_argument("--method", default="perstep_fp")
    p.add_argument("--seed", type=int, default=0)
    # launcher compatibility
    p.add_argument("--sim-python", default="")
    return p.parse_args(sys.argv[1:] if argv is None else argv)


def dir_words(u):
    w = [WORDS[d][0 if u[d] > 0 else 1] for d in range(3) if abs(u[d]) > 0.05]
    return " and ".join(w)


class Runner:
    def __init__(self, args):
        self.args = args
        self.b = Pi0LiberoBackend(args.checkpoint, args.batch, args.num_steps)
        self.mapper = NoiseMapper(calibrate(args.probe), self.b.H, self.b.internal_dim)
        self.fx = build_extra(self.b.raw_model, args.num_steps)
        self.rng = np.random.default_rng(args.seed)

    def pad(self, X):
        X = np.asarray(X, np.float32)
        n = X.shape[0]
        assert n <= self.b.batch
        return np.concatenate([X, np.repeat(X[-1:], self.b.batch - n, 0)]) if n < self.b.batch else X, n

    def call(self, fn, ctx, X, *extra, ctx2=None):
        Xp, n = self.pad(X)
        args = [self.b.inverter._state, ctx.payload.rep] + ([ctx2.payload.rep] if ctx2 is not None else []) + [
            self.b._jnp.asarray(Xp)] + list(extra)
        return np.asarray(fn(*args), np.float32)[:n]

    def env(self, X, state):
        return np.stack([self.b.to_env(x, state) for x in X])

    def disp(self, A, n):
        out = []
        for a in A:
            m = self.mapper.predicted_motion(a[:n])
            out.append([m["x"], m["y"], m["z"]])
        return np.asarray(out)

    def chunk(self, c, prompt):
        b, jnp = self.b, self.b._jnp
        state = c["state"]
        mk = lambda p: b.context({"observation/state": state, "observation/image": c["front"],
                                  "observation/wrist_image": c["wrist"], "prompt": p})
        ctx = mk(prompt)
        z0, n, u, g = c["z0"], int(c["n"]), c["u"], int(c["grip"])
        grip = {1: "close", -1: "open"}.get(g)
        X0 = b.denoise(ctx, z0[None])[0]
        Xs = X0.copy()
        Xs[:, :7] = b.to_internal(c["a_star"], state)[:, :7]
        base, a_star = self.env([X0], state)[0], c["a_star"]
        d_base, d_star = self.disp([base], n)[0], self.disp([a_star], n)[0]
        want = d_star - d_base
        out = dict(n=n, want_cm=want.tolist(), grip=grip, base_check=float(np.abs(base - c["base"]).max()),
                   methods={}, inv_under={})
        X = {"base": X0, "direct": Xs}
        # --- prompt
        obj = self.args.object
        words = dir_words(u)
        prompts = {"subtask": f"pick up the {obj}", "seen_phrase": f"pick up the {obj} and place it in the basket"}
        if words:
            prompts["dir_words"] = f"move {words} and {prompt}"
        ctxs = {"task": ctx}
        for name, p in prompts.items():
            ctxs[name] = mk(p)
            X[f"prompt:{name}"] = b.denoise(ctxs[name], z0[None])[0]
        if words:
            for w in (3.0,):
                X[f"prompt:cfg_w{w:g}"] = self.call(self.fx["cfg"], ctx, z0[None], jnp.float32(w), ctx2=ctxs["dir_words"])[0]
        # --- flow
        W = np.zeros_like(X0)
        for lam, t_stop in ((0.3, -1.0), (1.0, 0.5), (1.0, 0.3)):
            W[:, :7] = lam
            X[f"flow:guided_l{lam:g}_until{max(t_stop, 0):g}"] = self.call(
                self.fx["guided"], ctx, z0[None], jnp.asarray(np.broadcast_to(Xs, (b.batch,) + Xs.shape)),
                jnp.asarray(W), jnp.float32(t_stop))[0]
        for k in (3, 6):
            Xp, _ = self.pad(z0[None])
            Tp, _ = self.pad(Xs[None])
            X[f"flow:sdedit_t{k / self.args.num_steps:g}"] = np.asarray(self.fx["sdedit"](
                b.inverter._state, ctx.payload.rep, jnp.asarray(Xp), jnp.asarray(Tp), k), np.float32)[0]
        # --- noise
        zc, zs = b.invert(ctx, np.stack([X0, Xs]), self.args.method)
        dz = self.mapper.delta(Segment("q", n, {}, grip), u)
        eps = b.sample_noise(self.rng, 1)[0]
        Zn = np.stack([z0 + dz, zs + 0.3 * eps, zs * np.sqrt(zs.size / (zs ** 2).sum()), z0 + (zs - zc),
                       np.clip(zs, -2.5, 2.5)])
        Xn = b.denoise(ctx, Zn)
        for i, name in enumerate(("direction_template", "zstar+0.3eps", "zstar_radial", "z0+(zstar-zc)", "zstar_clip2.5")):
            X[f"noise:{name}"] = Xn[i]
        # --- selection 1: many ordinary pi0 samples, keep the one closest to the corrected displacement
        S = b.sample_noise(self.rng, 256)
        XS = b.denoise(ctx, S)
        DS = self.disp(self.env(XS, state), n) - d_base
        for N in (16, 64, 256):
            X[f"select:best_of_{N}"] = XS[int(np.argmin(np.linalg.norm(DS[:N] - want, axis=1)))]
        # --- selection 2: candidates that reach the correction, keep the most typical / the closest to base
        cands, cz = [], []
        for s in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5):
            E = b.sample_noise(self.rng, 8)
            for e in E:
                cz.append(s * zs + np.sqrt(max(0.0, 1 - s * s)) * e)
                cands.append(s)
        cz = np.stack(cz)
        XC = b.denoise(ctx, cz)
        AC = self.env(XC, state)
        DC = self.disp(AC, n) - d_base
        wn0 = float(want @ want)
        rc = DC @ want / wn0 if wn0 > 0.25 else np.ones(len(cz))
        gok = np.ones(len(cz), bool) if not grip else (np.sign(AC[:, :n, 6].mean(1)) == (1 if grip == "close" else -1))
        act = (cz[:, :10, :7] ** 2).mean((1, 2))
        far = np.linalg.norm((AC - base[None])[:, :, :7].reshape(len(cz), -1), axis=1)
        sel = dict(scales=cands, retention=rc.tolist(), active=act.tolist())
        for thr in (0.8, 0.5):
            ok = np.flatnonzero((rc >= thr) & gok)
            if len(ok):
                X[f"select:most_typical_r{thr:g}"] = XC[ok[np.argmin(act[ok])]]
                X[f"select:closest_base_r{thr:g}"] = XC[ok[np.argmin(far[ok])]]
                sel[f"r{thr:g}_scale_typical"] = cands[int(ok[np.argmin(act[ok])])]
            sel[f"r{thr:g}_found"] = bool(len(ok))
        out["selection"] = sel
        # --- score
        names = list(X)
        XX = np.stack([X[k] for k in names])
        A = self.env(XX, state)
        D = self.disp(A, n) - d_base
        Zt = np.concatenate([b.invert(ctx, XX[i:i + b.batch], self.args.method) for i in range(0, len(XX), b.batch)])
        wn = float(want @ want)
        for i, k in enumerate(names):
            m = dict(err_cm=float(np.linalg.norm(D[i] - want)), typ=zstats(Zt[i]),
                     moved_cm=float(np.linalg.norm(D[i])))
            if wn > 0.25:
                m["retention"] = float(D[i] @ want / wn)
            if grip:
                m["grip_ok"] = bool(np.sign(A[i, :n, 6].mean()) == (1 if grip == "close" else -1))
            out["methods"][k] = m
        # --- is there a condition under which a* is typical?
        for name, cx in ctxs.items():
            zs_c = b.invert(cx, Xs[None], self.args.method)[0]
            out["inv_under"][name] = zstats(zs_c)
        out["words"] = words
        return out


def summarize(out, rows, meta):
    med = lambda xs: float(np.median(xs)) if len(xs) else float("nan")
    names = list(rows[0]["methods"])
    for r in rows:
        for k in r["methods"]:
            if k not in names:
                names.append(k)
    md = ["# prompt_steering C: which change gets the demonstrated correction out of pi0?", "",
          f"Chunks: {len(rows)} (from {meta['chunks']}); median correction "
          f"{med([np.linalg.norm(r['want_cm']) for r in rows]):.2f} cm over the executed steps. "
          f"Max |base re-decode - saved base| {max(r['base_check'] for r in rows):.2g} (determinism check).", "",
          "retention: 1 = the full correction, 0 = pi0 alone. err: distance to the corrected displacement (cm). "
          "Typicality: invert the chunk under the ORIGINAL condition (task prompt + observation); "
          "N(0,I) gives 1.0. action block = rows 0-9, dims 0-6.", "",
          "| method | chunks | retention | err cm | gripper ok | action block z^2/n | z^2/n | chi z |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    res = {}
    for k in names:
        ms = [r["methods"][k] for r in rows if k in r["methods"]]
        ret = [m["retention"] for m in ms if "retention" in m]
        go = [m["grip_ok"] for m in ms if "grip_ok" in m]
        res[k] = dict(n=len(ms), retention=med(ret), err=med([m["err_cm"] for m in ms]),
                      grip_ok=float(np.mean(go)) if go else None,
                      active=med([m["typ"]["active_norm2"] for m in ms]), norm2=med([m["typ"]["norm2"] for m in ms]),
                      chi=med([m["typ"]["chi_z"] for m in ms]))
        e = res[k]
        gtxt = "-" if e["grip_ok"] is None else f"{e['grip_ok']:.0%}"
        md.append(f"| {k} | {e['n']} | {e['retention']:.2f} | {e['err']:.2f} | {gtxt} | "
                  f"{e['active']:.2f} | {e['norm2']:.3f} | {e['chi']:+.1f} |")
    groups = (("<2 cm", 0, 2), ("2-4 cm", 2, 4), (">4 cm", 4, 1e9))
    key = [k for k in ("direct", "select:best_of_16", "select:best_of_256", "select:most_typical_r0.8",
                       "select:closest_base_r0.8", "select:most_typical_r0.5", "flow:guided_l0.3_until0",
                       "flow:sdedit_t0.3", "noise:zstar_radial", "noise:zstar_clip2.5") if k in names]
    md += ["", "## By correction size (retention / action block z^2/n)", "",
           "| method | " + " | ".join(f"{g[0]} (n={sum(g[1] <= np.linalg.norm(r['want_cm']) < g[2] for r in rows)})"
                                     for g in groups) + " |",
           "|---|" + "---:|" * len(groups)]
    for k in key:
        cells = []
        for _, lo, hi in groups:
            ms = [r["methods"][k] for r in rows if k in r["methods"] and lo <= np.linalg.norm(r["want_cm"]) < hi]
            ret = [m["retention"] for m in ms if "retention" in m]
            cells.append(f"{med(ret):.2f} / {med([m['typ']['active_norm2'] for m in ms]):.2f}" if ms else "-")
        md.append(f"| {k} | " + " | ".join(cells) + " |")
    sels = [r["selection"] for r in rows if "selection" in r]
    if sels:
        md += ["", f"Selection 2 candidates: z = s z* + sqrt(1-s^2) eps, s in 1.0..0.5, 8 each. A candidate with "
                   f"retention >= 0.8 was found in {np.mean([s['r0.8_found'] for s in sels]):.0%} of chunks "
                   f"(>= 0.5: {np.mean([s['r0.5_found'] for s in sels]):.0%}); median chosen s (most typical, r>=0.8) "
                   f"{med([s['r0.8_scale_typical'] for s in sels if 'r0.8_scale_typical' in s]):.2f}."]
    md += ["", "## Inverting the corrected chunk a* under different conditions", "",
           "Is there a prompt under which Astra's chunk needs only ordinary noise?", "",
           "| condition | chunks | action block z^2/n | z^2/n | chi z |", "|---|---:|---:|---:|---:|"]
    conds = []
    for r in rows:
        for k in r["inv_under"]:
            if k not in conds:
                conds.append(k)
    for k in conds:
        v = [r["inv_under"][k] for r in rows if k in r["inv_under"]]
        res[f"inv_under:{k}"] = dict(n=len(v), active=med([x["active_norm2"] for x in v]), norm2=med([x["norm2"] for x in v]))
        md.append(f"| {k} | {len(v)} | {med([x['active_norm2'] for x in v]):.2f} | {med([x['norm2'] for x in v]):.3f} | "
                  f"{med([x['chi_z'] for x in v]):+.1f} |")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    (out / "summary.json").write_text(json.dumps(dict(meta=meta, results=res), indent=2) + "\n")


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(f for d in args.chunks.split(",") if d for f in Path(d).expanduser().glob("*/chunks_ep*.npz"))
    if not files:
        raise FileNotFoundError(f"no chunks_ep*.npz under {args.chunks}")
    run = Runner(args)
    chunks = []
    for f in files:
        a = np.load(f)
        prompt = str(a["prompt"])
        for i in range(len(a["n"])):
            c = {k: a[k][i] for k in ("front", "wrist", "state", "z0", "base", "a_star", "u", "grip", "n", "t")}
            mv = run.disp([c["a_star"]], int(c["n"]))[0] - run.disp([c["base"]], int(c["n"]))[0]
            if np.linalg.norm(mv) > args.min_correction or int(c["grip"]) != 0:
                chunks.append((str(f), i, prompt, c))
    rng = np.random.default_rng(args.seed)
    if len(chunks) > args.max_chunks:
        chunks = [chunks[i] for i in sorted(rng.choice(len(chunks), args.max_chunks, replace=False))]
    print(f"[prompt_steering] {len(files)} files, {len(chunks)} chunks", flush=True)
    rows, t0 = [], time.monotonic()
    for j, (f, i, prompt, c) in enumerate(chunks):
        try:
            r = run.chunk(c, prompt)
        except Exception:  # noqa: BLE001 - keep going; the chunk data stays on disk for a rerun
            import traceback
            print(f"[prompt_steering] chunk {f}#{i} failed:\n{traceback.format_exc()}", flush=True)
            continue
        r.update(file=f, index=i, t=int(c["t"]))
        rows.append(r)
        with open(out / "chunks.jsonl", "a") as fh:
            fh.write(json.dumps(r) + "\n")
        if rows and (j % 10 == 0 or j == len(chunks) - 1):
            print(f"[prompt_steering] {j + 1}/{len(chunks)} {time.monotonic() - t0:.0f}s", flush=True)
            summarize(out, rows, dict(chunks=args.chunks, n_files=len(files)))
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
