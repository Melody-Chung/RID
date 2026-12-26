"""vlm_planner: LLM planner -> text offsets ("dx+3cm 5step") -> untrained noise mapper -> frozen pi0.

Closed loop on unseen libero_90 tasks:
  1. observe; sample z_base ~ N(0, I); decode pi0's own chunk (for the planner's context)
  2. when the command queue is empty, ask the planner (front + wrist images, hand / object
     positions, pi0's own next-step motion, recent history) for 1-4 segments
  3. per segment: fresh observation and z_base, z = z_base + mapper(segment), decode, execute
     `steps` actions, re-observe (pi0 re-plans at every segment)
Steering arms (--steer):
  noise   the mapper's noise push (the method)            no inversion anywhere
  direct  the same offsets added to pi0's actions         planner upper bound (is the mapper the problem?)
  none    pi0's own actions; the planner still runs       (use --planner none for the plain baseline)
Outputs: episodes.jsonl (every segment, planner reply, mapper accuracy), ep<seed>.gif, summary.md/json.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from rid.action_execution import ACTION_EXECUTION
from rid.pi0_libero import Pi0LiberoBackend
from rid.probe import Simulator, execute_traj, policy_obs
from rid.recording import _write_video
from rid.mapper import AXES, NoiseMapper, Segment, calibrate, parse_segment
from experiments.planner_steering.vlm_planner.planner import make_planner


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sim-python", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--probe", required=True, help="direction_templates probe.npz: the mapper's calibration source")
    p.add_argument("--suite", default="libero_90")
    p.add_argument("--task-ids", default="46")
    p.add_argument("--seen", action="store_true",
                   help="the task is in pi0's training suites: say so in the planner prompt (default text: it is not)")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--max-t", type=int, default=400)
    p.add_argument("--planner", choices=("codex", "openai", "scripted", "none"), default="codex")
    p.add_argument("--llm-model", default="gpt-6-astra")
    p.add_argument("--llm-effort", default="medium")
    p.add_argument("--script", default="", help="scripted planner: 'dx+3cm 5step; 10step' (cycled)")
    p.add_argument("--steer", choices=("noise", "direct", "none"), default="noise")
    p.add_argument("--no-objects", action="store_true", help="do not give object positions to the planner")
    p.add_argument("--max-seg-steps", type=int, default=25)
    p.add_argument("--max-units", type=float, default=0.6, help="max env-action offset per step (mapper)")
    p.add_argument("--refine", type=int, default=5,
                   help="closed-loop solve iterations per segment: decode, compare the executed-row action "
                        "offset with the request, correct each axis by its secant slope (pi0 forward passes "
                        "only; no training, no inversion). 0 = open-loop mapper")
    p.add_argument("--no-zero-leak", action="store_true",
                   help="only correct commanded axes (default: also cancel offsets on uncommanded axes)")
    p.add_argument("--solve", choices=("rows", "mean"), default="rows",
                   help="rows: every executed row matches the request (no swerving inside a segment); "
                        "mean: only the segment's mean offset")
    p.add_argument("--no-grip-latch", dest="grip_latch", action="store_false",
                   help="default: grip=close/open stays in force until the planner changes it")
    p.add_argument("--no-adapt", dest="adapt", action="store_false",
                   help="do not carry the solved per-axis gain over to the next segment")
    p.add_argument("--baseline-steps", type=int, default=10)
    p.add_argument("--max-llm-calls", type=int, default=80)
    p.add_argument("--history", type=int, default=6)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--num-steps", type=int, default=10)
    p.add_argument("--gif-stride", type=int, default=2)
    args = p.parse_args(argv)
    args.task_list = [int(t) for t in args.task_ids.split(",") if t.strip()]
    args.task_id = args.task_list[0]           # Simulator.setup reads cfg.task_id
    return args


def gripper_state(obs, last_cmd=None):
    """Label from the last EXECUTED gripper action, not from the gap alone: an object between the
    fingers (the soup can is ~6.5 cm) keeps the gap wide while the gripper is closed on it."""
    q = np.asarray(obs["robot0_gripper_qpos"], np.float64)
    width = float(q[0] - q[1]) if q.size >= 2 else float(q[0])
    if last_cmd is None or last_cmd <= 0:
        label = "open (commanded open)"
    elif width > 0.005:
        label = "CLOSED on an object (commanded close; the fingers are stopped by something between them)"
    else:
        label = "closed on nothing (commanded close; fingers fully shut)"
    return f"{label}, finger gap {width * 100:.1f} cm", width


def scene_cm(env):
    s = env.call("scene")
    objects = {k: np.asarray(v) * 100 for k, v in s["bodies"].items()}
    objects.update({k: np.asarray(v) * 100 for k, v in s["handle_sites"].items()})
    return objects, s["objects_of_interest"]


class Episode:
    def __init__(self, env, backend, mapper, planner, args, seed):
        self.env, self.backend, self.mapper, self.planner, self.args = env, backend, mapper, planner, args
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.language = env.info["language"]
        self.history, self.records, self.frames = [], [], []
        self.llm_calls = 0
        self.last_grip = None          # last executed gripper action (+1 close, -1 open)
        self.gain = np.ones(6)         # online per-axis push scale (EMA of solved / open-loop push)
        self.t = 0
        self.grip = None               # latched gripper command ("close"/"open"), None = pi0 decides
        self.initial_objects = None

    def decode(self, ctx, z):
        return self.backend.to_env(self.backend.denoise(ctx, z[None])[0], ctx.state)

    def steer(self, ctx, z_base, base, seg):
        seg, u, info = self.mapper.plan(seg)
        n = seg.steps
        if self.args.steer == "none":
            return base, seg, info
        if self.args.steer == "direct":
            actions = base.copy()
            actions[:, :6] = np.clip(actions[:, :6] + u[None], -1, 1)
            g = seg.grip or (self.grip if self.args.grip_latch else None)
            if g:
                actions[:, 6] = 1.0 if g == "close" else -1.0
            return actions, seg, info
        scale = self.gain.copy() if self.args.adapt else np.ones(6)
        t0 = time.monotonic()
        actions, dz, sinfo = self.mapper.solve(
            lambda z: self.decode(ctx, z), z_base, base, seg, u, min(n, self.args.max_t - self.t),
            scale=scale, iters=self.args.refine, zero_leak=not self.args.no_zero_leak,
            rows=self.args.solve == "rows", grip=self.grip if self.args.grip_latch else None)
        info.update(sinfo)
        info["solve_s"] = time.monotonic() - t0
        if self.args.adapt:
            eff = self.mapper.effective_scale(dz, u)
            ok = np.isfinite(eff)
            self.gain[ok] = np.clip(0.5 * self.gain[ok] + 0.5 * eff[ok], 0.3, 3.0)
        info["init_scale"] = scale.tolist()
        info["noise_rms"] = float(np.sqrt((dz[:, :7] ** 2).mean()))
        return actions, seg, info

    def observe(self, obs):
        ctx = self.backend.context(policy_obs(obs, self.language))
        z_base = self.backend.sample_noise(self.rng)[0]
        base = self.decode(ctx, z_base)
        return ctx, z_base, base

    def ask(self, obs, ctx, base, t):
        grip_text, _ = gripper_state(obs, self.last_grip)
        pred = self.mapper.predicted_motion(base[:10])
        state = dict(instruction=self.language, t=t, max_t=self.args.max_t,
                     hand_cm=np.asarray(obs["robot0_eef_pos"]) * 100, gripper=grip_text,
                     pi0_next=dict(steps=10, x=pred["x"], y=pred["y"], z=pred["z"],
                                   grip="close" if base[:10, 6].mean() > 0 else "open"),
                     history=self.history[-self.args.history:])
        if not self.args.no_objects:
            state["objects"], state["objects_of_interest"] = scene_cm(self.env)
            if self.initial_objects is None:
                self.initial_objects = {k: np.array(v) for k, v in state["objects"].items()}
            state["moved_since_start"] = {
                k: (np.asarray(v) - self.initial_objects[k]).tolist() for k, v in state["objects"].items()
                if k in self.initial_objects and np.linalg.norm(np.asarray(v) - self.initial_objects[k]) > 2.0}
        state["grip_latch"] = self.grip if self.args.grip_latch else None
        pobs = policy_obs(obs, self.language)
        reply = self.planner(state, [pobs["observation/image"], pobs["observation/wrist_image"]])
        self.llm_calls += 1
        segs, errors = [], []
        for text in reply["commands"]:
            try:
                segs.append(parse_segment(text, self.args.max_seg_steps))
            except ValueError as e:
                errors.append(str(e))
        if not segs:
            segs = [Segment(f"{self.args.baseline_steps}step (fallback: unparsable reply)", self.args.baseline_steps)]
        for e in errors:
            self.history.append(dict(t=t, command=f"INVALID: {e}", moved=[0, 0, 0], gripper_after="-"))
        return reply, segs, errors

    def run(self):
        obs = self.env.call("episode", self.seed)
        t, success, queue, reply = 0, False, [], None
        while t < self.args.max_t and not success:
            self.t = t
            ctx, z_base, base = self.observe(obs)
            if not queue:
                if self.llm_calls >= self.args.max_llm_calls:
                    queue = [Segment(f"{self.args.baseline_steps}step (llm budget)", self.args.baseline_steps)]
                    reply = dict(thought="budget exhausted", commands=[], latency_s=0.0)
                else:
                    reply, queue, errors = self.ask(obs, ctx, base, t)
                    print(f"[vlm_planner] seed={self.seed} t={t} planner: {reply['commands']} "
                          f"({reply.get('latency_s', 0):.0f}s){' errors=' + str(errors) if errors else ''}", flush=True)
                fresh_reply = reply
            else:
                fresh_reply = None
            seg = queue.pop(0)
            actions, seg, info = self.steer(ctx, z_base, base, seg)
            n = min(seg.steps, self.args.max_t - t)
            hand0 = np.asarray(obs["robot0_eef_pos"]) * 100
            obs, images, rows = execute_traj(self.env, actions[:n], True)
            self.last_grip = float(actions[n - 1, 6])
            if seg.grip:
                self.grip = seg.grip
            self.frames.extend(images[::self.args.gif_stride])
            hand1 = np.asarray(obs["robot0_eef_pos"]) * 100
            t += n
            success = bool(self.env.check_success())
            requested = np.zeros(3)
            for axis, val in seg.offsets.items():
                if axis in ("x", "y", "z"):
                    requested[AXES.index(axis)] = val
            pi0_pred = self.mapper.predicted_motion(base[:n])
            offset_pred = self.mapper.predicted_motion(actions[:n] - base[:n])
            grip_text, _ = gripper_state(obs, self.last_grip)
            rec = dict(t=t - n, steps=n, command=seg.text, segment=seg.as_dict(), mapper=info,
                       planner=fresh_reply, hand_before=hand0.tolist(), hand_after=hand1.tolist(),
                       moved=(hand1 - hand0).tolist(), requested_cm=requested.tolist(),
                       pi0_pred_cm=[pi0_pred[a] for a in ("x", "y", "z")],
                       offset_cm_from_actions=[offset_pred[a] for a in ("x", "y", "z")],
                       action_offset=(actions[:n] - base[:n]).mean(0).tolist(),
                       requested_units=info.get("units_per_step"), gripper_after=grip_text, success=success)
            self.records.append(rec)
            self.history.append(dict(t=rec["t"], command=seg.text, moved=rec["moved"], gripper_after=grip_text))
        return dict(seed=self.seed, success=success, steps=t, llm_calls=self.llm_calls, segments=self.records)


def mapper_accuracy(episodes):
    """Requested env-action offset vs the offset the decoded chunk actually carries (executed rows).
    ratio: commanded axes; leak: |offset| on uncommanded axes (env units); grip_ok: asked gripper sign
    reached; within_10pct: commanded axes within 10% (or 0.03 units) of the request."""
    req, got, leak, grip, within, iters, secs, rowrms = [], [], [], [], [], [], [], []
    for ep in episodes:
        for s in ep["segments"]:
            u = s.get("requested_units")
            if u is None:
                continue
            off = s["action_offset"]
            for d in range(6):
                if abs(u[d]) > 1e-6:
                    req.append(u[d])
                    got.append(off[d])
                    within.append(abs(off[d] - u[d]) <= max(0.03, 0.1 * abs(u[d])))
                elif any(abs(x) > 1e-6 for x in u[:6]):
                    leak.append(abs(off[d]))
            g = s["segment"].get("grip")
            m = s.get("mapper") or {}
            if g:   # solver's check of the executed gripper action; older runs: offset sign only
                grip.append(m["grip_ok"] if "grip_ok" in m else (off[6] > -1e-6 if g == "close" else off[6] < 1e-6))
            if "row_rms" in m:
                rowrms.append(m["row_rms"])
            if "solve_iters" in m:
                iters.append(m["solve_iters"])
                secs.append(m.get("solve_s", 0.0))
    if not req:
        return None
    req, got = np.asarray(req), np.asarray(got)
    ratio = got / req
    return dict(n=len(req), median_ratio=float(np.median(ratio)),
                iqr=[float(np.percentile(ratio, 25)), float(np.percentile(ratio, 75))],
                sign_ok=float(np.mean(np.sign(got) == np.sign(req))),
                within_10pct=float(np.mean(within)),
                leak_median=float(np.median(leak)) if leak else 0.0,
                leak_p90=float(np.percentile(leak, 90)) if leak else 0.0,
                grip_ok=float(np.mean(grip)) if grip else float("nan"), grip_n=len(grip),
                solve_iters=float(np.mean(iters)) if iters else 0.0,
                row_rms_median=float(np.median(rowrms)) if rowrms else float("nan"),
                row_rms_p90=float(np.percentile(rowrms, 90)) if rowrms else float("nan"),
                solve_s=float(np.mean(secs)) if secs else 0.0)


def write_summary(out, meta, results):
    rows = []
    for task, eps in results.items():
        succ = sum(e["success"] for e in eps)
        acc = mapper_accuracy(eps)
        rows.append(dict(task=task, prompt=meta["prompts"][task], episodes=len(eps), success=succ,
                         mean_steps=float(np.mean([e["steps"] for e in eps])) if eps else 0,
                         llm_calls=int(sum(e["llm_calls"] for e in eps)), mapper=acc))
    (out / "summary.json").write_text(json.dumps(dict(meta=meta, rows=rows), indent=2) + "\n")
    a = meta["args"]
    md = [f"# vlm_planner: planner={a['planner']} steer={a['steer']} refine={a.get('refine')} solve={a.get('solve')} "
          f"grip_latch={a.get('grip_latch')} "
          f"adapt={a.get('adapt')} model={a['llm_model']}/{a['llm_effort']}", "",
          "| task | instruction | success | mean steps | planner calls | offset ratio median (IQR) | within 10% | "
          "sign ok | leak median / p90 | row error median / p90 | grip ok | solve iters / s |",
          "|---:|---|---:|---:|---:|---|---:|---:|---|---|---:|---|"]
    for r in rows:
        m = r["mapper"]
        head = (f"| {r['task']} | {r['prompt']} | {r['success']}/{r['episodes']} | {r['mean_steps']:.0f} | "
                f"{r['llm_calls']} |")
        if not m:
            md.append(head + " n/a | n/a | n/a | n/a | n/a | n/a | n/a |")
            continue
        md.append(head + f" {m['median_ratio']:.2f} ({m['iqr'][0]:.2f}-{m['iqr'][1]:.2f}), n={m['n']} | "
                  f"{m['within_10pct'] * 100:.0f}% | {m['sign_ok'] * 100:.0f}% | "
                  f"{m['leak_median']:.3f} / {m['leak_p90']:.3f} | "
                  f"{m['row_rms_median']:.3f} / {m['row_rms_p90']:.3f} | "
                  f"{m['grip_ok'] * 100:.0f}% (n={m['grip_n']}) | {m['solve_iters']:.1f} / {m['solve_s']:.2f} |")
    md += ["", "Offset ratio = mean action offset over the executed rows / the offset asked of the mapper, per "
           "commanded axis and segment (env-action units; 1 unit ~ 1-1.2 cm/step). Leak = |offset| on axes "
           "that were not commanded (0 = pi0's own motion untouched there). Row error = RMS over executed rows and axes of "
           "(row offset - request): swerving inside a segment. Grip ok = the gripper action moved "
           "toward the asked side (or already was there). `direct` is exact by construction."]
    (out / "summary.md").write_text("\n".join(md) + "\n")


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise FileExistsError(f"Existing results in {out}; use a new --out")
    calib = calibrate(args.probe)
    (out / "mapper_calibration.json").write_text(json.dumps(calib, indent=2) + "\n")
    backend = Pi0LiberoBackend(args.checkpoint, args.batch, args.num_steps)
    mapper = NoiseMapper(calib, backend.H, backend.internal_dim, args.max_units, args.max_seg_steps)
    planner = make_planner(args, mapper.describe(), out)
    meta = dict(args=vars(args), action_execution=ACTION_EXECUTION, prompts={})
    results = {}
    started = time.monotonic()
    for task in args.task_list:
        args.task_id = task
        tdir = out / f"{args.suite}_{task}"
        tdir.mkdir(exist_ok=True)
        env = Simulator(args, tdir)
        try:
            meta["prompts"][task] = env.info["language"]
            if not results:
                obs = env.call("episode", args.seed)
                backend.check_sampler(backend.context(policy_obs(obs, env.info["language"])))
            results[task] = []
            for ep in range(args.episodes):
                seed = args.seed + ep
                t0 = time.monotonic()
                episode = Episode(env, backend, mapper, planner, args, seed)
                res = episode.run()
                res["elapsed_s"] = time.monotonic() - t0
                results[task].append(res)
                with open(tdir / "episodes.jsonl", "a") as f:
                    f.write(json.dumps(res, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
                _write_video(str(tdir / f"ep{seed}_{'ok' if res['success'] else 'fail'}.gif"), [episode.frames], fps=10)
                print(f"[vlm_planner] {args.suite}_{task} seed={seed}: success={res['success']} steps={res['steps']} "
                      f"llm_calls={res['llm_calls']} {res['elapsed_s']:.0f}s", flush=True)
                meta["elapsed_s"] = time.monotonic() - started
                write_summary(out, meta, results)
        finally:
            env.close()
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
