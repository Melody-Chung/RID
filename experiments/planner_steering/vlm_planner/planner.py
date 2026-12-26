"""High-level planners for vlm_planner: return a list of command segments ("dx+3cm 5step", ...).

Backends
  codex     `codex exec` with the user's existing Codex login (no key handled here).
            Default model gpt-6-astra, reasoning effort medium, read-only sandbox, ephemeral.
  openai    OpenAI Responses API over HTTPS; needs OPENAI_API_KEY (OPENAI_BASE_URL optional).
  scripted  a fixed list of segments, repeated; for testing the mapper without an LLM.
  none      no steering: pi0 runs on its own (baseline).
"""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import urllib.request

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["thought", "commands"],
    "properties": {
        "thought": {"type": "string", "description": "short reasoning: where things are, what pi0 is doing wrong"},
        "commands": {"type": "array", "minItems": 1, "maxItems": 4, "items": {"type": "string"}},
    },
}

SYSTEM = """You are the high-level planner for a Franka robot arm in the LIBERO simulator.
A pretrained low-level policy (pi0) controls the arm and tries to do the task on its own, but this task
is NOT in its training data, so it often goes to the wrong place or does the wrong thing.
You cannot command the arm directly. You can only ADD OFFSETS on top of pi0's own motion
(this is implemented by shifting pi0's sampling noise). Each command segment looks like:

  "dx+3cm 5step"           go 3 cm further along world +x than pi0 would go, over the next 5 steps
  "dy-2cm dz+1cm 8step"    several axes at once
  "rz+15deg 10step"        rotation offsets (world axes, degrees)
  "grip=close 5step"       close the gripper (or grip=open). The gripper command LATCHES: it stays in force
                           in later segments until you give the other one (pi0 cannot drop a held object)
  "10step"                 no offset: let pi0 act on its own for 10 steps

Rules:
- World frame, centimeters: +z is up. Use the positions given below; do not rely on the image axes.
- The offset is RELATIVE to pi0's own motion. pi0's own predicted motion for the next steps is given;
  the hand will move roughly (pi0 motion + your offset).
- Max offset speed per axis is given below; longer moves must use more steps. 1 <= steps <= {max_steps}.
- One robot step is 50 ms. Positions are checked again after your commands are executed, and you will
  be asked again, so prefer short segments (5-15 steps) and correct as you go.
- Grasping: open gripper, move the fingers around the object (gripper center slightly above object center),
  close, then lift. The gripper center is the "hand" position.
- Gripper status "CLOSED on an object" means you ARE holding it (the finger gap stays wide because the object
  is between the fingers). It stays closed (latched) until you send grip=open; no need to repeat grip=close.
  Verify the grasp by checking that the object's position moves with the hand.
- Carrying: a held object hangs ~5-10 cm below the hand. Before moving horizontally toward a container, raise
  the hand to at least 20 cm above the container's position (z), and keep that height while moving; descend
  only when the hand is within ~2 cm (x and y) of the container center.
- If a container or another object is listed as MOVED since the start, you bumped it: stop moving toward it
  sideways, go up first, then re-approach its NEW position from above.
- Placing into a container: first lift so the held object clears the container rim, move until the hand is
  within ~2 cm (x and y) of the container center, lower to a few cm above the rim, and only then grip=open.
  Do not sweep the hand through the container; if the container moved, use its new position.
- Your offsets are executed accurately (the mapper checks each one before executing), so the remaining error
  comes from pi0's own motion: always read the 'hand moved' history and correct.
- Output 1-4 command strings, executed in order. Answer only with the JSON object; do not run any tools.
"""


# Tasks of pi0's own training suites (--seen): the sentence about the training data would be false.
UNSEEN_TEXT = """this task
is NOT in its training data, so it often goes to the wrong place or does the wrong thing."""
SEEN_TEXT = """this task
IS in its training data, so it can often do it alone, but it still fails at some starts."""
assert SYSTEM.count(UNSEEN_TEXT) == 1


def build_prompt(state: dict, max_steps: int, limits: str, seen: bool = False) -> str:
    system = SYSTEM.replace(UNSEEN_TEXT, SEEN_TEXT) if seen else SYSTEM
    lines = [system.replace("{max_steps}", str(max_steps)), "", f"Offset speed limits: {limits}.", "",
             f"TASK: {state['instruction']}",
             f"Time: step {state['t']} of {state['max_t']}.",
             f"Hand (gripper center) position [cm]: {fmt(state['hand_cm'])}",
             f"Gripper: {state['gripper']}"]
    if state.get("objects"):
        lines.append("Object positions [cm] (body origins; drawers/handles listed when known):")
        for name, pos in state["objects"].items():
            lines.append(f"  {name}: {fmt(pos)}")
        if state.get("objects_of_interest"):
            lines.append(f"Objects of interest for this task: {', '.join(state['objects_of_interest'])}")
            hand = [float(x) for x in state["hand_cm"]]
            for name in state["objects_of_interest"]:
                rel = [(key, pos) for key, pos in state["objects"].items() if key == name or key.startswith(name)]
                for key, pos in rel:
                    d = [float(p) - h for p, h in zip(pos, hand)]
                    lines.append(f"  vector hand -> {key}: dx {d[0]:+.1f}, dy {d[1]:+.1f}, dz {d[2]:+.1f} cm "
                                 f"(horizontal distance {(d[0] ** 2 + d[1] ** 2) ** 0.5:.1f} cm)")
    if state.get("moved_since_start"):
        lines.append("MOVED since the start of the episode (you or pi0 bumped these) [cm]:")
        for name, d in state["moved_since_start"].items():
            lines.append(f"  {name}: moved by {fmt(d)}")
    if state.get("grip_latch"):
        lines.append(f"Latched gripper command: {state['grip_latch']} (stays until you send the other one).")
    nxt = state["pi0_next"]
    lines.append(f"pi0's own plan for the next {nxt['steps']} steps (no offset): moves the hand by "
                 f"dx {nxt['x']:+.1f} cm, dy {nxt['y']:+.1f} cm, dz {nxt['z']:+.1f} cm; gripper {nxt['grip']}.")
    if state.get("history"):
        lines.append("Recent segments (your command -> what the hand actually did):")
        for h in state["history"]:
            lines.append(f"  t={h['t']}: {h['command']!r} -> hand moved dx {h['moved'][0]:+.1f} dy {h['moved'][1]:+.1f} "
                         f"dz {h['moved'][2]:+.1f} cm, gripper {h['gripper_after']}")
    lines.append("Images attached: front camera (agentview), then wrist camera.")
    return "\n".join(lines)


def fmt(v):
    return "(" + ", ".join(f"{float(x):+.1f}" for x in v) + ")"


def _png_bytes(image, upscale=2):
    from PIL import Image
    img = Image.fromarray(image)
    if upscale > 1:
        img = img.resize((img.width * upscale, img.height * upscale), Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class Planner:
    name = "base"

    def __call__(self, state: dict, images: list) -> dict:
        raise NotImplementedError


class NonePlanner(Planner):
    name = "none"

    def __init__(self, steps=10):
        self.steps = steps

    def __call__(self, state, images):
        return dict(thought="baseline", commands=[f"{self.steps}step"], latency_s=0.0)


class ScriptedPlanner(Planner):
    name = "scripted"

    def __init__(self, script: str):
        self.segments = [s.strip() for s in script.split(";") if s.strip()]
        self.i = 0

    def __call__(self, state, images):
        seg = self.segments[self.i % len(self.segments)]
        self.i += 1
        return dict(thought="scripted", commands=[seg], latency_s=0.0)


class CodexPlanner(Planner):
    """Shells out to `codex exec`; uses the login in ~/.codex (never reads the token)."""
    name = "codex"

    def __init__(self, model="gpt-6-astra", effort="medium", max_steps=25, limits="", log_dir=None,
                 timeout=300, retries=2, seen=False):
        self.model, self.effort, self.max_steps, self.limits = model, effort, max_steps, limits
        self.log_dir, self.timeout, self.retries = log_dir, timeout, retries
        self.calls = 0
        # Pluggable for other command languages (e.g. the qualitative planner in qual_rollout.py).
        self.schema = SCHEMA
        self.prompt_fn = lambda state: build_prompt(state, self.max_steps, self.limits, seen)
        self.parse_fn = parse_reply

    def __call__(self, state, images):
        prompt = self.prompt_fn(state)
        with tempfile.TemporaryDirectory(prefix="vlm_planner-codex-") as tmp:
            tmp = Path(tmp)
            (tmp / "schema.json").write_text(json.dumps(self.schema))
            paths = []
            for i, img in enumerate(images):
                p = tmp / f"view{i}.png"
                p.write_bytes(_png_bytes(img))
                paths.append(p)
            cmd = ["codex", "exec", "-m", self.model, "-c", f'model_reasoning_effort="{self.effort}"',
                   "-s", "read-only", "--ephemeral", "--skip-git-repo-check", "--ignore-user-config",
                   "--color", "never", "-C", str(tmp), "--output-schema", str(tmp / "schema.json"),
                   "-o", str(tmp / "out.json")]
            for p in paths:
                cmd += ["-i", str(p)]
            cmd.append("-")
            err = None
            for attempt in range(self.retries + 1):
                t0 = time.monotonic()
                try:
                    proc = subprocess.run(cmd, input=prompt, text=True, capture_output=True, timeout=self.timeout)
                except subprocess.TimeoutExpired:       # a hung call: ask the same question again (the simulator waits)
                    err = f"no answer in {self.timeout} s"
                    print(f"[planner] {err}, try {attempt + 1} of {self.retries + 1}", flush=True)
                    continue
                latency = time.monotonic() - t0
                out = tmp / "out.json"
                if proc.returncode == 0 and out.exists():
                    try:
                        result = self.parse_fn(out.read_text())
                        break
                    except ValueError as e:
                        err = str(e)
                else:
                    err = f"codex exit {proc.returncode}: {proc.stderr[-2000:]}"
            else:
                raise RuntimeError(f"codex planner failed after {self.retries + 1} tries: {err}")
        self.calls += 1
        self._log(prompt, result)
        return dict(result, latency_s=latency)

    def _log(self, prompt, result):
        if self.log_dir:
            with open(Path(self.log_dir) / "planner_calls.jsonl", "a") as f:
                f.write(json.dumps(dict(prompt=prompt, reply=result)) + "\n")


class OpenAIPlanner(Planner):
    """Responses API; the key comes only from the environment."""
    name = "openai"

    def __init__(self, model="gpt-6-astra", effort="medium", max_steps=25, limits="", log_dir=None,
                 timeout=300, retries=2, seen=False):
        self.seen = seen
        self.key = os.environ.get("OPENAI_API_KEY")
        if not self.key:
            raise RuntimeError("OPENAI_API_KEY is not set; export it, or use --planner codex")
        self.base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.model, self.effort, self.max_steps, self.limits = model, effort, max_steps, limits
        self.log_dir, self.timeout, self.retries = log_dir, timeout, retries

    def __call__(self, state, images):
        prompt = build_prompt(state, self.max_steps, self.limits, self.seen)
        content = [{"type": "input_text", "text": prompt}]
        for img in images:
            b64 = base64.b64encode(_png_bytes(img)).decode()
            content.append({"type": "input_image", "image_url": f"data:image/png;base64,{b64}"})
        body = {"model": self.model, "reasoning": {"effort": self.effort},
                "input": [{"role": "user", "content": content}],
                "text": {"format": {"type": "json_schema", "name": "plan", "schema": SCHEMA, "strict": True}}}
        err = None
        for attempt in range(self.retries + 1):
            t0 = time.monotonic()
            req = urllib.request.Request(f"{self.base}/responses", data=json.dumps(body).encode(),
                                         headers={"Authorization": f"Bearer {self.key}",
                                                  "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    reply = json.loads(r.read())
                text = reply.get("output_text") or "".join(
                    c.get("text", "") for o in reply.get("output", []) if o.get("type") == "message"
                    for c in o.get("content", []))
                result = parse_reply(text)
                break
            except Exception as e:  # noqa: BLE001 - retried, then reported
                err = repr(e)
                time.sleep(2 * (attempt + 1))
        else:
            raise RuntimeError(f"openai planner failed: {err}")
        if self.log_dir:
            with open(Path(self.log_dir) / "planner_calls.jsonl", "a") as f:
                f.write(json.dumps(dict(prompt=prompt, reply=result)) + "\n")
        return dict(result, latency_s=time.monotonic() - t0)


def parse_reply(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`").split("\n", 1)[-1]
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"planner reply is not JSON: {text[:300]!r}") from e
    if not isinstance(obj.get("commands"), list) or not obj["commands"]:
        raise ValueError(f"planner reply has no commands: {obj}")
    return dict(thought=str(obj.get("thought", "")), commands=[str(c) for c in obj["commands"]][:4])


def make_planner(args, limits, log_dir):
    if args.planner == "none":
        return NonePlanner(args.baseline_steps)
    if args.planner == "scripted":
        if not args.script:
            raise ValueError("--planner scripted needs --script 'dx+3cm 5step; 10step'")
        return ScriptedPlanner(args.script)
    kw = dict(model=args.llm_model, effort=args.llm_effort, max_steps=args.max_seg_steps,
              limits=limits, log_dir=log_dir, seen=getattr(args, "seen", False))
    if args.planner == "codex":
        return CodexPlanner(**kw)
    if args.planner == "openai":
        return OpenAIPlanner(**kw)
    raise ValueError(args.planner)
