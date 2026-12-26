"""vlm_planner qualitative LLM steering: the LLM gives a DIRECTION and a STRENGTH, never centimetres.

Each planner reply is one command that stays in force until it ends:
  direction        up to 3 of +x -x +y -y up down (world frame; combined = diagonal)
  strength         slight | moderate | strong | stop   (stop = no push, pi0 alone)
  adjust           none | more | less                  (scale the CURRENT push x1.5 / x0.67 instead)
  grip             open | close | keep                 (latched until changed)
  duration         short | medium | long               (8 / 16 / 24 steps)
  stop_when_above  object name or ""                   (end early when the hand is within 2.5 cm of it
                                                        horizontally; used when heading to something)
The planner is asked again only when the command ends (duration, stop_when_above, or success).

Executors (--steer), both a single pi0 decode per 8-step chunk, no solve:
  noise   decode(z + calibrated noise push for LEVEL * direction)   (direction_templates templates, open loop)
  direct  pi0 actions + LEVEL * direction                            (fixed action offset)
  none    pi0 alone (planner still called; for reference use --planner none)
Outputs: episodes.jsonl, planner_calls.jsonl, one GIF per episode with EVERY executed frame and the
current command printed under the image, summary.md.
"""

import json
from pathlib import Path
import time

import numpy as np

from rid.pi0_libero import Pi0LiberoBackend
from rid.probe import Simulator, execute_traj, policy_obs
from experiments.planner_steering.vlm_planner import planner as P
from rid.mapper import NoiseMapper, Segment, calibrate
from experiments.planner_steering.vlm_planner.rollout import Episode, gripper_state, parse_args as rollout_args, scene_cm

LEVELS = {"slight": 0.2, "moderate": 0.4, "strong": 0.8, "stop": 0.0}   # env-action units / step
DURATION = {"short": 8, "medium": 16, "long": 24}
DIRS = {"+x": (1, 0, 0), "-x": (-1, 0, 0), "+y": (0, 1, 0), "-y": (0, -1, 0), "up": (0, 0, 1), "down": (0, 0, -1)}
CHUNK = 8
NEAR_CM = 2.5

QSCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["thought", "direction", "strength", "adjust", "grip", "duration", "stop_when_above"],
    "properties": {
        "thought": {"type": "string"},
        "direction": {"type": "array", "items": {"type": "string", "enum": list(DIRS)}},
        "strength": {"type": "string", "enum": list(LEVELS)},
        "adjust": {"type": "string", "enum": ["none", "more", "less"]},
        "grip": {"type": "string", "enum": ["open", "close", "keep"]},
        "duration": {"type": "string", "enum": list(DURATION)},
        "stop_when_above": {"type": "string"},
    },
}

QSYSTEM = """You are the high-level planner for a Franka robot arm in the LIBERO simulator.
A pretrained low-level policy (pi0) moves the arm and tries to do the task on its own, but this task is NOT in
its training data, so it often goes to the wrong place or does the wrong thing. You cannot move the arm
directly and you never give distances. You only NUDGE pi0: pick a direction and a strength, and the push is
added on top of pi0's own motion (it is implemented by shifting pi0's sampling noise, so the effect is
approximate). Your command stays in force until it ends; then you see the new state and decide again.

Command fields:
  direction: up to 3 of "+x" "-x" "+y" "-y" "up" "down" (world frame, the same axes as the positions below;
             several = diagonal). Empty list = no push.
  strength:  "slight" (~0.2 cm/step extra), "moderate" (~0.4), "strong" (~0.8), or "stop" (no push: let pi0
             act alone). pi0 itself moves up to ~1-2 cm/step and may pull against you.
  adjust:    "more" / "less" = keep the current direction and make the push 1.5x stronger / weaker
             (use when your last command went the right way but too little / too much); otherwise "none".
  grip:      "open" / "close" / "keep". The gripper command LATCHES until you give the other one.
  duration:  "short" (8 steps), "medium" (16), "long" (24). One step is 50 ms.
  stop_when_above: name of an object from the list, or "". If set, the command ends as soon as the hand is
             within 2.5 cm of that object horizontally (x and y). Use it whenever you head toward something,
             with a long duration, so you do not need to estimate how long the move takes.

Guidance:
- Grasping: open the gripper, get the hand right above the object (stop_when_above), descend with "down"
  until the hand (gripper center) is about at the object's height, close, then go "up".
- Gripper status "CLOSED on an object" means you ARE holding it (the finger gap stays wide because the object
  is between the fingers). Check that the object's position moves with the hand.
- Carrying: first go up until the hand is at least ~20 cm above the target container/plate (compare z), then
  move horizontally with stop_when_above the target, then descend a little, then grip "open".
- If an object is listed as MOVED since the start, you bumped it: go up first, then re-approach its NEW position.
- Read the history (your command -> how the hand actually moved) and correct: if a push did too little, use
  "more" or a stronger level; if pi0 fights you near the goal, "stop" may let it finish on its own.
Answer only with the JSON object; do not run any tools.
"""


def qprompt(state):
    body = P.build_prompt(state, 25, "")
    body = "TASK:" + body.split("TASK:", 1)[1]
    return QSYSTEM + "\n" + body


def qparse(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`").split("\n", 1)[-1]
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"planner reply is not JSON: {text[:300]!r}") from e
    for k in QSCHEMA["required"]:
        if k not in obj:
            raise ValueError(f"missing {k}: {obj}")
    obj["direction"] = [d for d in obj["direction"] if d in DIRS][:3]
    if obj["strength"] not in LEVELS or obj["duration"] not in DURATION:
        raise ValueError(f"bad enum: {obj}")
    obj["commands"] = [describe(obj)]          # for logging compatibility
    return obj


def describe(c):
    d = ",".join(c["direction"]) or "-"
    s = c["strength"] if c.get("adjust", "none") == "none" else c["adjust"]
    extra = f" until above {c['stop_when_above']}" if c.get("stop_when_above") else ""
    return f"{d} {s} grip={c['grip']} {c['duration']}{extra}"


class QualEpisode(Episode):
    def __init__(self, env, backend, mapper, planner, args, seed):
        super().__init__(env, backend, mapper, planner, args, seed)
        self.level = 0.0
        self.calls_log = []

    def ask_q(self, obs, base, t):
        grip_text, _ = gripper_state(obs, self.last_grip)
        pred = self.mapper.predicted_motion(base[:10])
        objects, interest = scene_cm(self.env)
        if self.initial_objects is None:
            self.initial_objects = {k: np.array(v) for k, v in objects.items()}
        state = dict(instruction=self.language, t=t, max_t=self.args.max_t,
                     hand_cm=np.asarray(obs["robot0_eef_pos"]) * 100, gripper=grip_text,
                     pi0_next=dict(steps=10, x=pred["x"], y=pred["y"], z=pred["z"],
                                   grip="close" if base[:10, 6].mean() > 0 else "open"),
                     history=self.history[-self.args.history:], objects=objects, objects_of_interest=interest,
                     grip_latch=self.grip,
                     moved_since_start={k: (np.asarray(v) - self.initial_objects[k]).tolist()
                                        for k, v in objects.items() if k in self.initial_objects
                                        and np.linalg.norm(np.asarray(v) - self.initial_objects[k]) > 2.0})
        pobs = policy_obs(obs, self.language)
        reply = self.planner(state, [pobs["observation/image"], pobs["observation/wrist_image"]])
        self.llm_calls += 1
        return reply, objects

    def run(self):
        obs = self.env.call("episode", self.seed)
        t, success, cmd, remaining, start_hand, start_t = 0, False, None, 0, None, 0
        cur_text = "pi0 alone"
        while t < self.args.max_t and not success:
            self.t = t
            ctx, z_base, base = self.observe(obs)
            if remaining <= 0:
                if cmd is not None:                       # close the previous command in the history
                    hand = np.asarray(obs["robot0_eef_pos"]) * 100
                    self.history.append(dict(t=start_t, command=describe(cmd), moved=(hand - start_hand).tolist(),
                                             gripper_after=gripper_state(obs, self.last_grip)[0]))
                if self.llm_calls >= self.args.max_llm_calls:
                    cmd = dict(direction=[], strength="stop", adjust="none", grip="keep", duration="long",
                               stop_when_above="", thought="llm budget exhausted")
                else:
                    cmd, _ = self.ask_q(obs, base, t)
                if cmd["adjust"] in ("more", "less") and self.level > 0:
                    self.level = float(np.clip(self.level * (1.5 if cmd["adjust"] == "more" else 0.67), 0.1, 1.2))
                    if not cmd["direction"] and self.calls_log:
                        cmd["direction"] = self.calls_log[-1]["direction"]
                else:
                    self.level = LEVELS[cmd["strength"]]
                if cmd["grip"] in ("open", "close"):
                    self.grip = cmd["grip"]
                remaining, start_t = DURATION[cmd["duration"]], t
                start_hand = np.asarray(obs["robot0_eef_pos"]) * 100
                cur_text = describe(cmd)
                self.calls_log.append(dict(t=t, direction=cmd["direction"], level=self.level, text=cur_text,
                                           thought=cmd.get("thought", "")))
                print(f"[qual] seed={self.seed} t={t} cmd: {cur_text} (level {self.level:.2f}, "
                      f"{cmd.get('latency_s', 0):.0f}s)", flush=True)
            dvec = np.zeros(3)
            for d in cmd["direction"]:
                dvec += DIRS[d]
            u = np.zeros(6)
            if np.linalg.norm(dvec) > 0 and self.level > 0:
                u[:3] = self.level * dvec / np.linalg.norm(dvec)
            n = min(CHUNK, remaining, self.args.max_t - t)
            actions = self.execute_plan(ctx, z_base, base, u, n)
            obs, images, _ = execute_traj(self.env, actions[:n], True)
            self.last_grip = float(actions[n - 1, 6])
            for im in images:
                self.frames.append((im, f"t={t} {cur_text}"))
            hand1 = np.asarray(obs["robot0_eef_pos"]) * 100
            self.records.append(dict(t=t, steps=n, command=cur_text, u=u[:3].tolist(), grip=self.grip,
                                     offset=(actions[:n, :3] - base[:n, :3]).mean(0).tolist(),
                                     hand_after=hand1.tolist()))
            t += n
            remaining -= n
            success = bool(self.env.check_success())
            target = cmd.get("stop_when_above") or ""
            if target and remaining > 0:
                objects, _ = scene_cm(self.env)
                key = target if target in objects else next((k for k in objects if k.startswith(target)), None)
                if key is not None and np.linalg.norm((hand1 - objects[key])[:2]) < NEAR_CM:
                    remaining = 0
        return dict(seed=self.seed, success=success, steps=t, llm_calls=self.llm_calls,
                    commands=self.calls_log, segments=self.records)

    def execute_plan(self, ctx, z_base, base, u, n):
        grip = self.grip
        if self.args.steer == "none":
            return base
        if self.args.steer == "direct":
            actions = base.copy()
            actions[:, :6] = np.clip(actions[:, :6] + u[None], -1, 1)
            if grip:
                actions[:, 6] = 1.0 if grip == "close" else -1.0
            return actions
        dz = self.mapper.delta(Segment("q", n, {}, grip), u)
        actions = self.decode(ctx, z_base + dz)
        g = actions[:n, 6]
        if grip == "close" and g.min() <= 0 or grip == "open" and g.max() >= 0:
            dz[:, 6] *= 2.0
            actions = self.decode(ctx, z_base + dz)
        return actions


def write_gif(path, frames, fps=20):
    from PIL import Image, ImageDraw
    out = []
    for im, text in frames:
        img = Image.fromarray(im).resize((384, 384), Image.BILINEAR)
        canvas = Image.new("RGB", (384, 384 + 34), (0, 0, 0))
        canvas.paste(img, (0, 0))
        draw = ImageDraw.Draw(canvas)
        draw.text((4, 386), text[:64], fill=(255, 255, 255))
        if len(text) > 64:
            draw.text((4, 400), text[64:128], fill=(255, 255, 255))
        out.append(canvas)
    out[0].save(path, save_all=True, append_images=out[1:], duration=int(1000 / fps), loop=0, optimize=True)


def parse_args(argv=None):
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    return rollout_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise FileExistsError(f"Existing results in {out}; use a new --out")
    calib = calibrate(args.probe)
    backend = Pi0LiberoBackend(args.checkpoint, args.batch, args.num_steps)
    mapper = NoiseMapper(calib, backend.H, backend.internal_dim, args.max_units, args.max_seg_steps)
    if args.planner == "codex":
        planner = P.CodexPlanner(model=args.llm_model, effort=args.llm_effort, log_dir=out)
        planner.schema, planner.prompt_fn, planner.parse_fn = QSCHEMA, qprompt, qparse
    elif args.planner == "none":
        planner = lambda state, images: dict(thought="baseline", direction=[], strength="stop", adjust="none",
                                             grip="keep", duration="long", stop_when_above="", latency_s=0.0)
    else:
        raise ValueError("qual_rollout supports --planner codex or none")
    task = args.task_list[0]
    args.task_id = task
    tdir = out / f"{args.suite}_{task}"
    tdir.mkdir(exist_ok=True)
    env = Simulator(args, tdir)
    results = []
    try:
        obs = env.call("episode", args.seed)
        backend.check_sampler(backend.context(policy_obs(obs, env.info["language"])))
        for ep in range(args.episodes):
            seed = args.seed + ep
            t0 = time.monotonic()
            episode = QualEpisode(env, backend, mapper, planner, args, seed)
            res = episode.run()
            res["elapsed_s"] = time.monotonic() - t0
            results.append(res)
            with open(tdir / "episodes.jsonl", "a") as f:
                f.write(json.dumps(res, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
            write_gif(str(tdir / f"ep{seed}_{'ok' if res['success'] else 'fail'}.gif"), episode.frames)
            print(f"[qual] {args.suite}_{task} seed={seed}: success={res['success']} steps={res['steps']} "
                  f"llm_calls={res['llm_calls']} {res['elapsed_s']:.0f}s", flush=True)
            md = [f"# vlm_planner qualitative LLM steering: steer={args.steer} planner={args.planner} "
                  f"model={args.llm_model}/{args.llm_effort}", "", f"Task {task}: {env.info['language']}", "",
                  "| seed | success | steps | LLM calls | GIF |", "|---:|---:|---:|---:|---|"]
            for r in results:
                g = f"ep{r['seed']}_{'ok' if r['success'] else 'fail'}.gif"
                md.append(f"| {r['seed']} | {r['success']} | {r['steps']} | {r['llm_calls']} | {args.suite}_{task}/{g} |")
            md.append(f"\nSuccess {sum(r['success'] for r in results)}/{len(results)}, mean LLM calls "
                      f"{np.mean([r['llm_calls'] for r in results]):.1f}")
            (out / "summary.md").write_text("\n".join(md) + "\n")
            (out / "summary.json").write_text(json.dumps(dict(args=vars(args), results=[
                {k: v for k, v in r.items() if k != "segments"} for r in results]), indent=2, default=str) + "\n")
    finally:
        env.close()
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
