"""retarget_rl step 0: how far can noise (OOD allowed) / residual / noise selection move pi0's grasp point? See DESIGN.md.

Closed loop, pi0-LIBERO, 8-step chunks. A hand-written controller steers only x/y toward a target g until pi0 first
closes the gripper; after that pi0 runs alone.

    launch experiments.mapper_vs_frs.retarget_rl.run_reach --out runs/mapper_vs_frs/retarget_rl/full --task-ids 46,58 --episodes 5
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from rid.pi0_libero import Pi0LiberoBackend
from rid.probe import Simulator, policy_obs
from rid.recording import _write_video
from rid.mapper import NoiseMapper, Segment, calibrate
from rid.sim_pool import Decoder

ARMS = ("pi0", "select16", "noise_push", "residual")
SEG = 8
LIFT_CM = 3.0
AFTER_CLOSE = 64
DIRS = {"+x": (1, 0), "-x": (-1, 0), "+y": (0, 1), "-y": (0, -1)}
NOT_OTHER = ("basket", "tray", "plate", "bowl", "rack", "cabinet", "table", "stove", "microwave", "shelf", "caddy",
             "floor", "wall", "box")


def typ(z, dims=7):
    return float((np.asarray(z)[..., :dims] ** 2).mean())


def bodies_cm(scene):
    return {k: np.asarray(v, np.float64) * 100 for k, v in scene["bodies"].items()}


def make_targets(scene, offsets, max_other):
    """[(name, kind, g_xy (cm), named_object or None)]"""
    b = bodies_cm(scene)
    interest = list(scene["objects_of_interest"])
    obj = interest[0]
    o = b[obj][:2]
    out = [("own", "own", o.copy(), obj)]
    for d, (dx, dy) in DIRS.items():
        for cm in offsets:
            out.append((f"{d}{cm:g}", "offset", o + cm * np.array([dx, dy]), None))
    others = [k for k in b if k not in interest and not any(w in k.lower() for w in NOT_OTHER)]
    for k in sorted(others)[:max_other]:
        out.append((f"obj:{k}", "other", b[k][:2].copy(), k))
    return out


class Episode:
    def __init__(self, sim, dec, backend, mapper, args, seed):
        self.sim, self.dec, self.b, self.m, self.args, self.seed = sim, dec, backend, mapper, args, seed
        self.ups = {ax: (mapper.calib["axes"]["+" + ax]["unit_per_step"], mapper.calib["axes"]["-" + ax]["unit_per_step"])
                    for ax in ("x", "y")}

    def pred_xy(self, act):
        m = self.m.predicted_motion(act)
        return np.array([m["x"], m["y"]])

    def units(self, e, n):
        """cm wanted over n steps -> per-step action offset, per axis, clipped to +-u_max."""
        u = np.zeros(2)
        for i, ax in enumerate(("x", "y")):
            ups = self.ups[ax][0] if e[i] >= 0 else self.ups[ax][1]
            u[i] = e[i] / (n * ups)
        return np.clip(u, -self.args.u_max, self.args.u_max)

    def run(self, arm, target, frames=None, K=None):
        a = self.args
        K = a.K if K is None else K
        obs = self.sim.call("episode", self.seed)
        b0 = bodies_cm(self.sim.call("scene"))
        rng0 = np.random.default_rng(1000 * self.seed)
        rng_x = np.random.default_rng(1000 * self.seed + 777)
        name, kind, g, named = target if target is not None else ("none", "none", None, None)
        steer = arm != "pi0" and g is not None
        end_t = a.max_t
        t, success, close = 0, False, None
        lifted, chunks, path = None, [], []
        while t < end_t and not success:
            n = min(SEG, end_t - t)
            hand = np.asarray(obs["robot0_eef_pos"], np.float64) * 100
            z0 = self.b.sample_noise(rng0, 1)
            info = {}
            if steer and arm == "select16":
                Z = np.concatenate([z0, self.b.sample_noise(rng_x, K - 1)]) if K > 1 else z0
                A = self.dec([obs] * K, Z)
                d = [float(np.linalg.norm(hand[:2] + self.pred_xy(A[k][:n]) - g)) for k in range(K)]
                k = int(np.argmin(d))
                act, zu = A[k], Z[k]
                info = dict(chosen=k, pred_err=d[k], pred_err_base=d[0])
            else:
                base = self.dec([obs], z0)[0]
                act, zu = base, z0[0]
                if steer:
                    e = g - hand[:2] - self.pred_xy(base[:n])
                    u = self.units(e, n)
                    info = dict(u=u.round(4).tolist(), want_cm=e.round(2).tolist())
                    if arm == "residual":
                        act = base.copy()
                        act[:, :2] = np.clip(act[:, :2] + u[None], -1, 1)
                    elif arm == "noise_push":
                        u6 = np.zeros(6)
                        u6[:2] = u
                        act, dz, sinfo = self.m.solve(lambda z: self.dec([obs], [z])[0], z0[0], base,
                                                      Segment("steer", n, {}, None), u6, n, zero_leak=False,
                                                      max_push=a.max_push, iters=a.iters)
                        zu = z0[0] + dz
                        got = (act[:n, :2] - base[:n, :2]).mean(0)
                        info.update(got_u=got.round(4).tolist(), solve_err=round(sinfo["final_err_max"], 4),
                                    push_max=float(np.abs(dz).max()))
                    info["pred_err"] = float(np.linalg.norm(hand[:2] + self.pred_xy(act[:n]) - g))
            # stop the chunk at pi0's first close, so no steering is applied after it
            if close is None:
                cl = np.flatnonzero(act[:n, 6] > 0)
                if cl.size:
                    n = int(cl[0]) + 1
            res = self.sim.call("execute_traj", act[:n], frames is not None)
            obs, rows = res[0], res[2]
            if frames is not None:
                frames.extend(res[1][::a.gif_stride])
            path.extend((rows[:, :3] * 100).round(2).tolist())
            if close is None and act[n - 1, 6] > 0:
                close = dict(t=t + n, xyz=(rows[n - 1, :3] * 100).round(2).tolist())
                steer = False
                if kind != "own" and kind != "none":
                    end_t = min(a.max_t, t + n + AFTER_CLOSE)
            t += n
            success = bool(self.sim.call("success"))
            if lifted is None:
                bc = bodies_cm(self.sim.call("scene"))
                up = [k for k in bc if k in b0 and bc[k][2] - b0[k][2] > LIFT_CM]
                if up:
                    lifted = dict(t=t, body=max(up, key=lambda k: bc[k][2] - b0[k][2]))
            chunks.append(dict(t=t, n=n, hand=hand.round(2).tolist(), typ=typ(zu), **info))
        return dict(arm=arm, seed=self.seed, target=name, kind=kind, g=None if g is None else g.round(2).tolist(),
                    named=named, success=success, steps=t, close=close, lifted=lifted,
                    typ_mean=float(np.mean([c["typ"] for c in chunks])), chunks=chunks, path=path)


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sim-python", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--probe", default="rid/assets/pi0_libero_mapper.json", help="direction_templates probe (mapper)")
    p.add_argument("--suite", default="libero_90")
    p.add_argument("--task-ids", default="46,58")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--max-t", type=int, default=400)
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--offsets", default="2,4,8", help="cm")
    p.add_argument("--targets", default="", help="comma list of target names to keep (default all)")
    p.add_argument("--max-other", type=int, default=4)
    p.add_argument("--K", type=int, default=16)
    p.add_argument("--u-max", type=float, default=1.0, help="max per-step x/y offset, action units")
    p.add_argument("--max-push", type=float, default=8.0, help="max noise push per element (noise_push)")
    p.add_argument("--iters", type=int, default=3, help="mapper secant iterations")
    p.add_argument("--num-steps", type=int, default=10)
    p.add_argument("--gif-stride", type=int, default=2)
    p.add_argument("--gif-seeds", type=int, default=1)
    p.add_argument("--gif-targets", default="own,+x8,-y8")
    p.add_argument("--check-k1", action="store_true", help="sanity: select16 with K=1 must equal pi0")
    a = p.parse_args(sys.argv[1:] if argv is None else argv)
    a.task_list = [int(x) for x in a.task_ids.split(",") if x]
    a.arm_list = [x for x in a.arms.split(",") if x]
    a.offset_list = [float(x) for x in a.offsets.split(",") if x]
    a.target_keep = [x for x in a.targets.split(",") if x]
    if [x for x in a.arm_list if x not in ARMS]:
        p.error("bad arm")
    a.task_id = a.task_list[0]
    return a


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise SystemExit(f"{out}/summary.json exists; use a new --out")
    backend = Pi0LiberoBackend(args.checkpoint, args.K, args.num_steps)
    calib = calibrate(args.probe)
    mapper = NoiseMapper(calib, backend.H, backend.internal_dim)
    (out / "mapper_calibration.json").write_text(json.dumps(calib, indent=2))
    print(f"[retarget_rl] arms={args.arm_list} tasks={args.task_list} K={args.K} u_max={args.u_max} "
          f"max_push={args.max_push}; cm per action unit per step: "
          + ", ".join(f"{k} {v['unit_per_step']:.3f}" for k, v in calib["axes"].items() if k[1:] in ("x", "y")),
          flush=True)
    for task in args.task_list:
        args.task_id = task
        tdir = out / f"{args.suite}_{task}"
        tdir.mkdir(exist_ok=True)
        done = set()
        if (tdir / "episodes.jsonl").exists():
            for line in open(tdir / "episodes.jsonl"):
                r = json.loads(line)
                done.add((r["arm"], r["seed"], r["target"]))
        sim = Simulator(args, tdir)
        try:
            lang = sim.info["language"]
            dec = Decoder(backend, lang)
            obs = sim.call("episode", args.seed)
            scene = sim.call("scene")
            print(f"[retarget_rl] task={task} '{lang}' interest={scene['objects_of_interest']} "
                  f"bodies={sorted(scene['bodies'])}", flush=True)
            ctx = backend.context(policy_obs(obs, lang))
            z = backend.sample_noise(np.random.default_rng(0), 1)
            a1, a2 = dec([obs], z), dec([obs], z)
            a3 = backend.to_env(backend.denoise(ctx, z)[0], ctx.state)
            check = dict(determinism=float(np.max(np.abs(a1 - a2))), batched_vs_single=float(np.max(np.abs(a1[0] - a3))))
            print(f"[retarget_rl] sanity: same noise twice {check['determinism']:.3g}, batched vs backend "
                  f"{check['batched_vs_single']:.3g}", flush=True)
            for ep in range(args.episodes):
                seed = args.seed + ep
                E = Episode(sim, dec, backend, mapper, args, seed)
                sim.call("episode", seed)
                targets = make_targets(sim.call("scene"), args.offset_list, args.max_other)
                if args.target_keep:
                    targets = [x for x in targets if x[0] in args.target_keep]
                if ep == 0:
                    print(f"[retarget_rl] targets: {[x[0] for x in targets]}", flush=True)
                jobs = [("pi0", None)] if "pi0" in args.arm_list else []
                jobs += [(arm, tg) for tg in targets for arm in args.arm_list if arm != "pi0"]
                for arm, tg in jobs:
                    tname = "none" if tg is None else tg[0]
                    if (arm, seed, tname) in done:
                        continue
                    t0 = time.monotonic()
                    gif = ep < args.gif_seeds and (tg is None or tg[0] in args.gif_targets.split(","))
                    frames = [] if gif else None
                    r = E.run(arm, tg, frames)
                    r.update(task=task, elapsed_s=time.monotonic() - t0)
                    with open(tdir / "episodes.jsonl", "a") as f:
                        f.write(json.dumps(r) + "\n")
                    if frames:
                        _write_video(str(tdir / f"{arm}_{tname}_s{seed}.gif"), [frames], fps=10)
                    cl = r["close"]["xyz"][:2] if r["close"] else None
                    err = (float(np.linalg.norm(np.array(cl) - np.array(r["g"]))) if cl and r["g"] else float("nan"))
                    print(f"[retarget_rl] task={task} seed={seed} arm={arm} target={tname}: close={cl} err={err:.1f}cm "
                          f"lifted={(r['lifted'] or {}).get('body')} success={r['success']} typ={r['typ_mean']:.2f} "
                          f"steps={r['steps']} {r['elapsed_s']:.0f}s", flush=True)
                if args.check_k1 and ep == 0 and "pi0" in args.arm_list and targets:
                    r1 = E.run("select16", targets[1], None, K=1)
                    r0 = [json.loads(l) for l in open(tdir / "episodes.jsonl")
                          if json.loads(l)["arm"] == "pi0" and json.loads(l)["seed"] == seed][0]
                    m = min(len(r0["path"]), len(r1["path"]))
                    check["k1_vs_pi0_cm"] = float(np.max(np.abs(np.array(r0["path"][:m]) - np.array(r1["path"][:m]))))
                    print(f"[retarget_rl] sanity: select16 K=1 vs pi0 max path diff {check['k1_vs_pi0_cm']:.3g} cm", flush=True)
            (tdir / "sanity.json").write_text(json.dumps(check))
        finally:
            sim.close()
    print("===== retarget_rl collect wrote", out, flush=True)


if __name__ == "__main__":
    main()
