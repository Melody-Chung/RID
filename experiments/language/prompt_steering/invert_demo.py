"""prompt_steering B: Astra demonstrates, pi0's flow is inverted. Is the corrected behaviour in pi0's distribution?

The qualitative LLM planner (vlm_planner qual_rollout, gpt-6-astra) steers pi0 on an unseen task. Per 8-step chunk:
  base  = decode(z0)                          pi0's own chunk
  a*    = base + LEVEL * direction, gripper latched     (the demonstrated, corrected chunk; whole 50 rows)
  z*    = invert(a*)   zc = invert(base)      (perstep_fp; zc is the control: inversion of pi0's own chunk)
Measured every chunk:
  recon      |decode(z*) - a*| over the executed steps (cm): does any noise reproduce a* at all
  noise OOD  |z|^2/n (N(0,I): 1.0 +- 0.035 for n=1600), share of |z|>3, the action-relevant block
             (rows 0-9, dims 0-6) |z|^2/n, for z0, zc, z*
  action OOD Mahalanobis distance of a*'s 8-step displacement (cm) from 16 pi0 samples, and of base
  neighbourhood  decode(z* + sigma*eps), sigma in SIGMAS: how much of the correction (a* - base) survives
             (retention = projection / |correction|) and whether the gripper agrees; and the same sigma
             around z0 as the natural spread
Arms (--arm):
  direct  execute a*  (vlm_planner direct; this is also where the analysis comes from)
  inv     execute decode(z* + sigma_exec * eps): fresh noise sampled NEAR the inverted demonstration
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from rid.pi0_libero import Pi0LiberoBackend
from rid.probe import Simulator
from experiments.planner_steering.vlm_planner import planner as P
from rid.mapper import NoiseMapper, calibrate
from experiments.planner_steering.vlm_planner.qual_rollout import QSCHEMA, QualEpisode, qparse, qprompt, write_gif
from experiments.planner_steering.vlm_planner.rollout import parse_args as rollout_args

SIGMAS = (0.1, 0.3, 0.6, 1.0)
NEIGH = 8
CLOUD = 16


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=("direct", "inv"), required=True)
    p.add_argument("--sigma-exec", type=float, default=0.3)
    p.add_argument("--method", default="perstep_fp")
    extra, rest = p.parse_known_args(sys.argv[1:] if argv is None else argv)
    args = rollout_args(rest + ["--steer", "direct"])
    args.arm, args.sigma_exec, args.method = extra.arm, extra.sigma_exec, extra.method
    return args


def zstats(z):
    n = z.size
    return dict(norm2=float((z ** 2).sum() / n), chi_z=float(((z ** 2).sum() - n) / np.sqrt(2 * n)),
                over3=float((np.abs(z) > 3).mean()), maxabs=float(np.abs(z).max()),
                active_norm2=float((z[:10, :7] ** 2).mean()))


class InvEpisode(QualEpisode):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.analysis = []
        self.saved = dict(front=[], wrist=[], state=[], z0=[], base=[], a_star=[], executed=[], u=[], grip=[], n=[], t=[])

    def decode_many(self, ctx, Z):
        X = self.backend.denoise(ctx, Z)
        return np.stack([self.backend.to_env(x, ctx.state) for x in X])

    def disp(self, envs, n):
        out = []
        for a in envs:
            m = self.mapper.predicted_motion(a[:n])
            out.append([m["x"], m["y"], m["z"]])
        return np.asarray(out)

    def execute_plan(self, ctx, z_base, base, u, n):
        b, grip = self.backend, self.grip
        n = max(int(n), 1)
        a_star = base.copy()
        a_star[:, :6] = np.clip(a_star[:, :6] + u[None], -1, 1)
        if grip:
            a_star[:, 6] = 1.0 if grip == "close" else -1.0
        actions = self._analyse(ctx, z_base, base, a_star, u, n, grip)
        sv = self.saved
        sv["front"].append(np.asarray(ctx.obs["observation/image"], np.uint8))
        sv["wrist"].append(np.asarray(ctx.obs["observation/wrist_image"], np.uint8))
        sv["state"].append(np.asarray(ctx.state, np.float32))
        sv["z0"].append(np.asarray(z_base, np.float32))
        sv["base"].append(np.asarray(base, np.float32))
        sv["a_star"].append(a_star.astype(np.float32))
        sv["executed"].append(np.asarray(actions, np.float32))
        sv["u"].append(np.asarray(u, np.float32))
        sv["grip"].append({"close": 1, "open": -1}.get(grip, 0))
        sv["n"].append(n)
        sv["t"].append(self.t)
        return actions

    def save_chunks(self, path):
        np.savez_compressed(path, prompt=np.array(self.language), **{k: np.stack(v) if len(v) else np.zeros(0)
                                                                     for k, v in self.saved.items()})

    def _analyse(self, ctx, z_base, base, a_star, u, n, grip):
        b = self.backend
        X0 = b.denoise(ctx, z_base[None])[0]
        Xs = X0.copy()
        Xs[:, :7] = b.to_internal(a_star, ctx.state)[:, :7]
        zc, zs = b.invert(ctx, np.stack([X0, Xs]), self.args.method)
        a_rec = self.decode_many(ctx, zs[None])[0]
        d_base, d_star = self.disp([base], n)[0], self.disp([a_star], n)[0]
        want = d_star - d_base
        rec = dict(t=self.t, n=n, want_cm=want.tolist(), grip=grip,
                   recon_cm=float(np.linalg.norm(self.disp([a_rec], n)[0] - d_star)),
                   recon_grip_ok=None if not grip else bool(np.sign(a_rec[:n, 6]).mean() * (1 if grip == "close" else -1) > 0),
                   z0=zstats(z_base), zc=zstats(zc), zs=zstats(zs),
                   dz_norm=float(np.linalg.norm(zs - zc)), dz_active_share=float(((zs - zc)[:10, :7] ** 2).sum()
                                                                                / max(((zs - zc) ** 2).sum(), 1e-12)))
        # action-space distribution: pi0's own samples at this state
        S = b.sample_noise(self.rng, CLOUD)
        D_S = self.disp(self.decode_many(ctx, S), n)
        mu, cov = D_S.mean(0), np.cov(D_S.T) + 0.01 * np.eye(3)
        inv = np.linalg.inv(cov)
        maha = lambda d: float(np.sqrt((d - mu) @ inv @ (d - mu)))
        rec.update(cloud_sd_cm=np.sqrt(np.diag(cov)).tolist(), maha_star=maha(d_star), maha_base=maha(d_base),
                   nearest_cm=float(np.linalg.norm(D_S - d_star, axis=1).min()))
        # neighbourhood of z* (and of z0 for the natural spread)
        wn = float(want @ want)
        rec["neigh"] = {}
        for s in SIGMAS:
            eps = b.sample_noise(self.rng, NEIGH)
            A_n = self.decode_many(ctx, np.concatenate([zs[None] + s * eps, z_base[None] + s * eps]))
            D_n = self.disp(A_n, n)
            near, ctrl = D_n[:NEIGH] - d_base, D_n[NEIGH:] - d_base
            ent = dict(spread_cm=float(np.linalg.norm(near - near.mean(0), axis=1).mean()),
                       ctrl_spread_cm=float(np.linalg.norm(ctrl - ctrl.mean(0), axis=1).mean()))
            if wn > 0.25:
                ent["retention"] = float(np.median(near @ want / wn))
                ent["ctrl_retention"] = float(np.median(ctrl @ want / wn))
            if grip:
                sign = 1 if grip == "close" else -1
                ent["grip_ok"] = float((np.sign(A_n[:NEIGH, :n, 6].mean(1)) == sign).mean())
            rec["neigh"][str(s)] = ent
        # back into the typical set: radial projection of z*, and the inverted correction moved onto z0
        if wn > 0.25:
            z_proj = zs * np.sqrt(zs.size / (zs ** 2).sum())
            z_move = z_base + (zs - zc)
            A_p = self.decode_many(ctx, np.stack([z_proj, z_move]))
            D_p = self.disp(A_p, n) - d_base
            rec["proj_retention"] = float(D_p[0] @ want / wn)
            rec["moved_retention"] = float(D_p[1] @ want / wn)
            rec["z_move"] = zstats(z_move)
        self.analysis.append(rec)
        if self.args.arm == "inv":
            eps = b.sample_noise(self.rng, 1)[0]
            return self.decode_many(ctx, (zs + self.args.sigma_exec * eps)[None])[0]
        return a_star


def summarize(out, args, results, analysis):
    A = [r for r in analysis]
    mv = [r for r in A if np.linalg.norm(r["want_cm"]) > 0.5]
    med = lambda xs: float(np.median(xs)) if len(xs) else float("nan")
    md = [f"# prompt_steering B: Astra demonstration -> inversion (arm={args.arm}, sigma_exec={args.sigma_exec})", "",
          f"Task {args.task_list[0]}, model {args.llm_model}/{args.llm_effort}, inversion {args.method}", "",
          "| seed | success | steps | LLM calls |", "|---:|---:|---:|---:|"]
    for r in results:
        md.append(f"| {r['seed']} | {r['success']} | {r['steps']} | {r['llm_calls']} |")
    md += ["", f"Chunks analysed: {len(A)}; with a correction > 0.5 cm: {len(mv)} "
               f"(median |correction| {med([np.linalg.norm(r['want_cm']) for r in mv]):.2f} cm)", "",
           "## Does some noise reproduce the corrected chunk?", "",
           f"- median recon error |decode(z*) - a*|: {med([r['recon_cm'] for r in mv]):.3f} cm (moving chunks), "
           f"gripper reproduced in {np.mean([r['recon_grip_ok'] for r in A if r['recon_grip_ok'] is not None] or [np.nan]):.0%}", "",
           "## Is the inverted noise out of distribution?", "",
           "N(0, I) with n=1600: |z|^2/n = 1.00 +- 0.035 (chi z-score within +-3). zc = inversion of pi0's own chunk (control).", "",
           "| noise | median abs z^2/n | p90 | median chi z | share abs z>3 | active block z^2/n |", "|---|---:|---:|---:|---:|---:|"]
    for k, label in (("z0", "z0 sampled"), ("zc", "zc = inv(base)"), ("zs", "z* = inv(a*)")):
        v = [r[k] for r in mv]
        md.append(f"| {label} | {med([x['norm2'] for x in v]):.3f} | {np.percentile([x['norm2'] for x in v], 90) if v else np.nan:.3f} | "
                  f"{med([x['chi_z'] for x in v]):+.1f} | {med([x['over3'] for x in v]):.4f} | {med([x['active_norm2'] for x in v]):.2f} |")
    md += ["", f"- |z* - zc| median {med([r['dz_norm'] for r in mv]):.1f} (|z| itself is ~40); "
               f"share of it in rows 0-9 / dims 0-6: {med([r['dz_active_share'] for r in mv]):.2f}", "",
           "## Is the corrected ACTION inside pi0's sample cloud? (16 samples, 8-step displacement)", "",
           f"- pi0 sample spread (sd per axis, median): {np.median([r['cloud_sd_cm'] for r in mv], 0).round(2).tolist() if mv else '-'} cm",
           f"- Mahalanobis: base {med([r['maha_base'] for r in mv]):.1f}, corrected a* {med([r['maha_star'] for r in mv]):.1f} "
           f"(p90 {np.percentile([r['maha_star'] for r in mv], 90) if mv else np.nan:.1f}); "
           f"share of a* within Mahalanobis 3: {np.mean([r['maha_star'] < 3 for r in mv]) if mv else np.nan:.0%}",
           f"- nearest pi0 sample to a*: median {med([r['nearest_cm'] for r in mv]):.2f} cm", "",
           "## Noise near z*: does the correct behaviour survive?", "",
           "retention = projection of (decoded - base) on the correction / |correction|^2 (1 = full correction kept); "
           "control = the same sigma around z0.", "",
           "| sigma | retention near z* | control around z0 | spread near z* cm | natural spread cm | gripper ok near z* |",
           "|---:|---:|---:|---:|---:|---:|"]
    for s in SIGMAS:
        e = [r["neigh"][str(s)] for r in mv]
        g = [r["neigh"][str(s)]["grip_ok"] for r in A if "grip_ok" in r["neigh"][str(s)]]
        md.append(f"| {s} | {med([x['retention'] for x in e if 'retention' in x]):.2f} | "
                  f"{med([x['ctrl_retention'] for x in e if 'ctrl_retention' in x]):.2f} | "
                  f"{med([x['spread_cm'] for x in e]):.2f} | {med([x['ctrl_spread_cm'] for x in e]):.2f} | "
                  f"{np.mean(g) if g else np.nan:.0%} |")
    md += ["", "## Back into the typical set", "",
           f"- z* radially scaled to abs z^2/n = 1: retention {med([r['proj_retention'] for r in mv if 'proj_retention' in r]):.2f}",
           f"- z0 + (z* - zc) (the inverted correction moved onto pi0's own noise): retention "
           f"{med([r['moved_retention'] for r in mv if 'moved_retention' in r]):.2f}, its abs z^2/n "
           f"{med([r['z_move']['norm2'] for r in mv if 'z_move' in r]):.2f}"]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    (out / "summary.json").write_text(json.dumps(dict(args=vars(args), results=[
        {k: v for k, v in r.items() if k != "segments"} for r in results]), indent=2, default=str) + "\n")


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise FileExistsError(f"Existing results in {out}; use a new --out")
    backend = Pi0LiberoBackend(args.checkpoint, args.batch, args.num_steps)
    mapper = NoiseMapper(calibrate(args.probe), backend.H, backend.internal_dim, args.max_units, args.max_seg_steps)
    planner = P.CodexPlanner(model=args.llm_model, effort=args.llm_effort, log_dir=out)
    planner.schema, planner.prompt_fn, planner.parse_fn = QSCHEMA, qprompt, qparse
    task = args.task_list[0]
    args.task_id = task
    tdir = out / f"{args.suite}_{task}"
    tdir.mkdir(exist_ok=True)
    env = Simulator(args, tdir)
    results, analysis = [], []
    try:
        for ep in range(args.episodes):
            seed = args.seed + ep
            t0 = time.monotonic()
            episode = InvEpisode(env, backend, mapper, planner, args, seed)
            res = episode.run()
            res["elapsed_s"] = time.monotonic() - t0
            results.append(res)
            for r in episode.analysis:
                r["seed"] = seed
            analysis.extend(episode.analysis)
            episode.save_chunks(tdir / f"chunks_ep{seed}.npz")
            with open(tdir / "episodes.jsonl", "a") as f:
                f.write(json.dumps(res, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
            with open(out / "analysis.jsonl", "a") as f:
                for r in episode.analysis:
                    f.write(json.dumps(r) + "\n")
            write_gif(str(tdir / f"ep{seed}_{'ok' if res['success'] else 'fail'}.gif"), episode.frames)
            print(f"[prompt_steering] arm={args.arm} seed={seed}: success={res['success']} steps={res['steps']} "
                  f"llm_calls={res['llm_calls']} {res['elapsed_s']:.0f}s", flush=True)
            summarize(out, args, results, analysis)
    finally:
        env.close()
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
