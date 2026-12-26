"""prompt_steering A: a prompt as the primitive. What does a modifier word ("forward") do, and can it live in noise?

At every state along oracle-driven episodes (tasks 58 / 46, no LLM) and for the SAME K noises z:
  A  = decode(z | base prompt)       e.g. "grasp"              / "pick up the ketchup"
  B  = decode(z | modified prompt)   e.g. "grasp forward"      / "move forward and pick up the ketchup"
  word effect in action space   da = B - A            (first 8 steps, cm + gripper)
  word effect in noise space    dz = inv_A(B) - inv_A(A)
      inv_A = perstep_fp inversion under the BASE prompt. The control term inv_A(A) cancels the
      inversion's own drift (flow_inversion 1b: inverting pi0's own chunk does not return the sampled z).
Train seeds -> template T[word] = mean dz over states and samples.
Test seeds (held-out states):  decode(z + T | base prompt) - decode(z | base prompt)  vs the true da there,
  also under the task's own prompt, and a random control of the same norm.
Outputs: states.jsonl (per state, per family/word stats), templates.npz, summary.md / summary.json.
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from rid.pi0_libero import Pi0LiberoBackend
from rid.probe import Simulator, policy_obs
from rid.mapper import NoiseMapper, calibrate
from experiments.planner_steering.vlm_planner.rollout import parse_args as rollout_args
from experiments.planner_steering.vlm_planner.stress import OracleEpisode

WORDS = ("forward", "backward", "left", "right", "up", "down")
EXEC = 8


def families(obj):
    return {
        "bare": ("grasp", {"forward": "grasp forward"}),
        "obj": (f"pick up the {obj}", {w: f"move {w} and pick up the {obj}" for w in WORDS}),
    }


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, default=8, help="noises per state")
    p.add_argument("--train-seeds", default="100,101")
    p.add_argument("--test-seeds", default="102,103")
    p.add_argument("--method", default="perstep_fp")
    extra, rest = p.parse_known_args(sys.argv[1:] if argv is None else argv)
    args = rollout_args(rest + ["--planner", "none", "--steer", "direct"])
    args.k, args.method = extra.k, extra.method
    args.train_seeds = [int(s) for s in extra.train_seeds.split(",") if s]
    args.test_seeds = [int(s) for s in extra.test_seeds.split(",") if s]
    args.arm, args.radius, args.lam, args.k_samples, args.max_attempts = "direct", 2.0, 0.5, 1, 3
    return args


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 1e-9 and nb > 1e-9 else float("nan")


class Probe(OracleEpisode):
    """Oracle episode; every observation also runs the prompt analysis."""

    def __init__(self, env, backend, mapper, args, seed, task, phase, templates):
        super().__init__(env, backend, mapper, args, seed, 0.0)
        self.task, self.phase, self.templates = task, phase, templates
        obj = env.call("scene")["objects_of_interest"][0]
        self.fams = families(obj.rsplit("_", 1)[0].replace("_", " "))
        self.rows, self.dz = [], {}          # dz[(fam, word)] -> list of (H, D) per-state means

    def disp(self, envs):
        """(K, H, 7) env actions -> (K, 4): x, y, z cm over EXEC steps + mean gripper action."""
        out = []
        for a in envs:
            m = self.mapper.predicted_motion(a[:EXEC])
            out.append([m["x"], m["y"], m["z"], float(a[:EXEC, 6].mean())])
        return np.asarray(out)

    def decode_all(self, ctx, Z):
        X = self.backend.denoise(ctx, Z)
        return X, np.stack([self.backend.to_env(x, ctx.state) for x in X])

    def observe(self, obs):
        b = self.backend
        Z = b.sample_noise(self.rng, self.args.k)
        ctx_o = b.context(policy_obs(obs, self.language))
        _, A_o = self.decode_all(ctx_o, Z)
        row = dict(task=self.task, seed=self.seed, t=self.t, phase=self.phase,
                   hand=(np.asarray(obs["robot0_eef_pos"]) * 100).tolist(), fam={})
        for fam, (base, mods) in self.fams.items():
            ctx_a = b.context(policy_obs(obs, base))
            X_a, A_a = self.decode_all(ctx_a, Z)
            D_a = self.disp(A_a)
            ent = dict(base_motion=D_a.mean(0).tolist(), words={})
            if self.phase == "train":
                Zc = b.invert(ctx_a, X_a, self.args.method)                      # control inversion
            for w, mod in mods.items():
                ctx_b = b.context(policy_obs(obs, mod))
                X_b, A_b = self.decode_all(ctx_b, Z)
                da = self.disp(A_b) - D_a                                        # (K, 4)
                e = dict(da=da.mean(0).tolist(), da_sd=da.std(0).tolist())
                if self.phase == "train":
                    Zb = b.invert(ctx_a, X_b, self.args.method)
                    _, A_rec = self.decode_all(ctx_a, Zb)
                    rec = np.abs(self.disp(A_rec) - self.disp(A_b))[:, :3].max(1)
                    dz = Zb - Zc
                    e.update(recon_cm=float(np.median(rec)), dz_norm=float(np.linalg.norm(dz, axis=(1, 2)).mean()),
                             dz_active_frac=float((dz[:, :10, :7] ** 2).sum() / max((dz ** 2).sum(), 1e-12)),
                             zb_norm2=float((Zb ** 2).sum((1, 2)).mean() / Zb[0].size),
                             zc_norm2=float((Zc ** 2).sum((1, 2)).mean() / Zc[0].size))
                    self.dz.setdefault((fam, w), []).append(dz.mean(0))
                else:
                    T = self.templates[(fam, w)]
                    R = self.templates[("random", fam, w)]
                    for name, dzt, ctx, ref in (("transfer", T, ctx_a, D_a), ("random", R, ctx_a, D_a),
                                                ("transfer_task_prompt", T, ctx_o, self.disp(A_o))):
                        _, A_t = self.decode_all(ctx, Z + dzt[None])
                        got = (self.disp(A_t) - ref).mean(0)
                        e[name] = got.tolist()
                ent["words"][w] = e
            row["fam"][fam] = ent
        self.rows.append(row)
        return ctx_o, Z[0], A_o[0]


def summarize(out, rows, templates, meta):
    md = ["# prompt_steering A: prompt as primitive (modifier word -> action effect -> noise)", "",
          f"States: train {sum(r['phase'] == 'train' for r in rows)}, test {sum(r['phase'] == 'test' for r in rows)}; "
          f"K={meta['k']} noises per state; inversion {meta['method']}; first {EXEC} steps.", "",
          "da = decode(z | modified) - decode(z | base), same z. x, y, z in cm over 8 steps; g = mean gripper action change.",
          "Consistency = mean pairwise cosine of the per-state da (xyz) across states (1 = same direction everywhere).", ""]
    res = {}
    tr = [r for r in rows if r["phase"] == "train"]
    te = [r for r in rows if r["phase"] == "test"]
    md += ["## 1. What the word does to pi0's actions (all states)", "",
           "| family | word | median dx | median dy | median dz | median dg | median abs move cm | states with move>0.5cm | consistency cos |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for fam in ("bare", "obj"):
        for w in WORDS:
            das = np.array([r["fam"][fam]["words"][w]["da"] for r in rows if w in r["fam"][fam]["words"]])
            if not len(das):
                continue
            xyz = das[:, :3]
            mag = np.linalg.norm(xyz, axis=1)
            u = xyz[mag > 1e-6] / mag[mag > 1e-6, None]
            pc = float(((u @ u.T).sum() - len(u)) / max(len(u) * (len(u) - 1), 1))
            med = np.median(das, 0)
            res[f"{fam}/{w}/action"] = dict(median=med.tolist(), mag=float(np.median(mag)),
                                            moved=float((mag > 0.5).mean()), consistency=pc)
            md.append(f"| {fam} | {w} | {med[0]:+.2f} | {med[1]:+.2f} | {med[2]:+.2f} | {med[3]:+.2f} | "
                      f"{np.median(mag):.2f} | {(mag > 0.5).mean():.0%} | {pc:.2f} |")
    md += ["", "## 2. The word effect as a noise offset (train states)", "",
           "recon = |decode(inv_base(B) | base) - B| over 8 steps (cm): can the base prompt reproduce the modified action at all.",
           "|z|^2/n: N(0, I) gives 1.0. active = share of dz energy in rows 0-9, dims 0-6. "
           "split-half cos = cosine between templates from two halves of the train states.", "",
           "| family | word | median recon cm | dz norm | active share | inv(B) abs z^2/n | inv(A) abs z^2/n | split-half cos | template norm |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for (fam, w), T in ((k, v) for k, v in templates.items() if len(k) == 2):
        es = [r["fam"][fam]["words"][w] for r in tr]
        half = templates[("halves", fam, w)]
        sh = cos(half[0].ravel(), half[1].ravel())
        res[f"{fam}/{w}/noise"] = dict(recon=float(np.median([e["recon_cm"] for e in es])), split_half=sh,
                                       norm=float(np.linalg.norm(T)))
        md.append(f"| {fam} | {w} | {np.median([e['recon_cm'] for e in es]):.2f} | {np.mean([e['dz_norm'] for e in es]):.1f} | "
                  f"{np.mean([e['dz_active_frac'] for e in es]):.2f} | {np.mean([e['zb_norm2'] for e in es]):.2f} | "
                  f"{np.mean([e['zc_norm2'] for e in es]):.2f} | {sh:.2f} | {np.linalg.norm(T):.1f} |")
    md += ["", "## 3. Transfer: frozen template at held-out states", "",
           "cos = cosine (xyz) between the template's effect and the word's TRUE effect at that state; "
           "ratio = projection of the effect on the true da / |da|. Medians over test states with |da| > 0.5 cm.", "",
           "| family | word | test states | transfer cos | transfer ratio | random cos | random ratio | task-prompt cos | task-prompt ratio |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for fam in ("bare", "obj"):
        for w in WORDS:
            es = [r["fam"][fam]["words"][w] for r in te if w in r["fam"][fam]["words"]]
            if not es:
                continue
            vals = {}
            n = 0
            for name in ("transfer", "random", "transfer_task_prompt"):
                cs, rs = [], []
                for e in es:
                    true = np.asarray(e["da"][:3])
                    if np.linalg.norm(true) <= 0.5:
                        continue
                    got = np.asarray(e[name][:3])
                    cs.append(cos(got, true))
                    rs.append(float(got @ true / (true @ true)))
                n = len(cs)
                vals[name] = (float(np.median(cs)) if cs else float("nan"), float(np.median(rs)) if rs else float("nan"))
            res[f"{fam}/{w}/transfer"] = dict(n=n, **{k: v for k, v in vals.items()})
            md.append(f"| {fam} | {w} | {n} | {vals['transfer'][0]:.2f} | {vals['transfer'][1]:.2f} | "
                      f"{vals['random'][0]:.2f} | {vals['random'][1]:.2f} | {vals['transfer_task_prompt'][0]:.2f} | "
                      f"{vals['transfer_task_prompt'][1]:.2f} |")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    (out / "summary.json").write_text(json.dumps(dict(meta=meta, results=res), indent=2) + "\n")


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise FileExistsError(f"Existing results in {out}; use a new --out")
    backend = Pi0LiberoBackend(args.checkpoint, args.batch, args.num_steps)
    mapper = NoiseMapper(calibrate(args.probe), backend.H, backend.internal_dim, args.max_units, args.max_seg_steps)
    rows, dzs, templates = [], {}, {}
    rng = np.random.default_rng(0)
    t_start = time.monotonic()
    for phase, seeds in (("train", args.train_seeds), ("test", args.test_seeds)):
        if phase == "test":
            for key, lst in dzs.items():
                arr = np.stack(lst)
                templates[key] = arr.mean(0)
                templates[("halves",) + key] = (arr[0::2].mean(0), arr[1::2].mean(0))
                r = rng.standard_normal(arr.shape[1:]).astype(np.float32)
                templates[("random",) + key] = r * np.linalg.norm(templates[key]) / np.linalg.norm(r)
            np.savez(out / "templates.npz", **{"/".join(k): v for k, v in templates.items() if k[0] not in ("halves",)})
        for task in args.task_list:
            args.task_id = task
            tdir = out / f"{args.suite}_{task}"
            tdir.mkdir(exist_ok=True)
            env = Simulator(args, tdir)
            try:
                for seed in seeds:
                    t0 = time.monotonic()
                    ep = Probe(env, backend, mapper, args, seed, task, phase, templates)
                    ep.run()
                    for key, lst in ep.dz.items():
                        dzs.setdefault(key, []).extend(lst)
                    rows.extend(ep.rows)
                    with open(out / "states.jsonl", "a") as f:
                        for r in ep.rows:
                            f.write(json.dumps(r) + "\n")
                    print(f"[prompt_steering] {phase} task={task} seed={seed}: success={ep.success} states={len(ep.rows)} "
                          f"{time.monotonic() - t0:.0f}s", flush=True)
            finally:
                env.close()
    meta = dict(k=args.k, method=args.method, tasks=args.task_list, train=args.train_seeds, test=args.test_seeds,
                elapsed_s=time.monotonic() - t_start)
    summarize(out, rows, templates, meta)
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
