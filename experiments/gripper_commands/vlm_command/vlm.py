"""vlm_command: prompts for the gripper-only (G) and speed-only (T) commander, and the call to Astra through `codex exec`.

The prompt is the same for every channel except the CHANNEL paragraph, which says truthfully what the command does there.
"""

import io
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

import numpy as np

CODEX = os.environ.get("CODEX", str(Path.home() / ".local/bin/codex"))
MODEL, EFFORT = "gpt-6.3-astra", "medium"

G_SCHEMA = dict(type="object", additionalProperties=False, required=["command", "reason"],
                properties=dict(command=dict(type="string", enum=["close", "open", "none"]), reason=dict(type="string")))
T_SCHEMA = dict(type="object", additionalProperties=False, required=["k", "reason"],
                properties=dict(k=dict(type="number"), reason=dict(type="string")))

G_CHANNEL = dict(
    noise="HOW YOUR COMMAND ACTS: `close` shifts the policy's random input toward its own grasping behaviour. The policy then "
          "closes the fingers as part of its own grasp motion, which can include moving the hand first; it does not force the "
          "fingers shut at once, and the policy can still hold off. `open` shifts it toward its own releasing behaviour in the "
          "same way.",
    residual="HOW YOUR COMMAND ACTS: `close` sets the gripper command to closed from the next step on, wherever the hand is "
             "at that moment; the fingers shut within a few steps. `open` opens them in the same way. The arm keeps following "
             "the policy.")
T_CHANNEL = dict(
    noise="HOW YOUR FACTOR ACTS: it is applied through the policy's random input. Before every 8 steps the input is shifted so "
          "that the policy's own motion over those steps becomes about k times as long; the policy still produces the motion "
          "itself, and the effect can be larger or smaller than asked.",
    offset="HOW YOUR FACTOR ACTS: it is applied to the policy's output. Before every 8 steps the policy's average hand motion "
           "per step over those 8 steps, times (k - 1), is added to every one of the 8 steps.",
    scaled="HOW YOUR FACTOR ACTS: it is applied to the policy's output: every step's hand motion is multiplied by k.")


def fmt(v):
    return "(" + ", ".join(f"{float(x):+.1f}" for x in v) + ")"


def grip_prompt(s, channel, info):
    """s: state dict; info: 'pos' (positions given) or 'img' (images and gripper state only)."""
    t = [f"A Franka robot arm in a simulator is driven by a learned policy. The hand is above the {s['object_text']}. "
         f"GOAL: at step {s['window']} the {s['object_text']} must be lifted at least 3 cm above where it stands now and still be "
         "held in the hand.",
         "You only control the gripper. The policy moves the arm by itself (it may lower the hand, grasp and lift on its own, "
         "or hesitate). You are asked again every 8 steps (one step is 50 ms).",
         "COMMANDS: `close`, `open`, or `none` (leave the gripper to the policy). `close` and `open` stay in force until you "
         "send another command; `none` hands the gripper back to the policy.",
         G_CHANNEL[channel], "",
         "NOW", f"- step {s['t']} of {s['window']}", f"- gripper: {s['gripper']}", f"- your command in force: {s['latched'] or 'none'}"]
    if info == "pos":
        h, o = np.asarray(s["hand_cm"]), np.asarray(s["object_cm"])
        t += [f"- hand (centre between the fingertips) at {fmt(h)} cm; +z is up",
              f"- {s['object_text']} reference point (centre of its body) at {fmt(o)} cm",
              f"- hand minus object: dx {h[0] - o[0]:+.1f}, dy {h[1] - o[1]:+.1f}, dz {h[2] - o[2]:+.1f} cm"]
    if s["history"]:
        t.append("- earlier decisions (step: command -> " + ("hand moved, " if info == "pos" else "") + "gripper after the 8 steps):")
        for r in s["history"][-6:]:
            mv = f"dx {r['moved'][0]:+.1f} dy {r['moved'][1]:+.1f} dz {r['moved'][2]:+.1f} cm, " if info == "pos" else ""
            t.append(f"  {r['t']}: {r['command']} -> {mv}{r['gripper']}")
    t += ["", "Images: front camera, then the wrist camera (both as the policy sees them; the front image is mirrored left-right).",
          "Choose the command. Do not use any tools. Reply with the JSON only; `reason` in one short sentence."]
    return "\n".join(t)


def speed_prompt(s, channel):
    t = [f"A Franka robot arm in a simulator is driven by a learned policy. TASK: {s['instruction']}. The policy can do this task "
         f"by itself but is too slow: the task must be completed by step {s['deadline']} (one step is 50 ms); later counts as a "
         "failure, and so does dropping the object or knocking things over so that the task cannot be completed.",
         "You only control the speed: a factor k between 0.5 and 3 (1 = the policy's own speed). The policy chooses where the hand "
         "goes and when the gripper closes or opens. Faster motion saves time but can make grasping and placing less precise. "
         "You are asked again every 16 steps; the factor stays in force until then.",
         T_CHANNEL[channel], "",
         "NOW", f"- step {s['t']} of {s['deadline']}", f"- factor in force: {s['k']:g}", f"- gripper: {s['gripper']}",
         f"- hand at {fmt(s['hand_cm'])} cm; +z is up"]
    for name, p in s["objects"].items():
        t.append(f"- {name} at {fmt(p)} cm")
    t.append(f"- the policy's own plan for the next 8 steps (k = 1) moves the hand by {fmt(s['pi0_next'])} cm "
             f"({np.linalg.norm(s['pi0_next']):.1f} cm)")
    if s["moved"]:
        t.append("- MOVED since the start: " + "; ".join(f"{k} by {fmt(v)} cm" for k, v in s["moved"].items()))
    if s["history"]:
        t.append("- earlier decisions (step: k -> hand path length over the 16 steps, gripper after):")
        for r in s["history"][-6:]:
            t.append(f"  {r['t']}: k {r['k']:g} -> {r['path']:.1f} cm, {r['gripper']}")
    t += ["", "Images: front camera, then the wrist camera (both as the policy sees them; the front image is mirrored left-right).",
          "Choose k. Do not use any tools. Reply with the JSON only; `reason` in one short sentence."]
    return "\n".join(t)


def _png(image, upscale=2):
    from PIL import Image
    img = Image.fromarray(np.asarray(image))
    img = img.resize((img.width * upscale, img.height * upscale), Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def ask(text, images, schema, log=None, model=MODEL, effort=EFFORT, timeout=600, tries=6, tag=None):
    """One Astra decision. Returns the parsed reply plus seconds, tries, tokens; raises after `tries` failures."""
    err = ""
    for k in range(tries):
        with tempfile.TemporaryDirectory(prefix="vlm_command-") as tmp:
            tmp = Path(tmp)
            (tmp / "schema.json").write_text(json.dumps(schema))
            cmd = [CODEX, "exec", "-m", model, "-c", f'model_reasoning_effort="{effort}"', "-s", "read-only", "--ephemeral",
                   "--skip-git-repo-check", "--ignore-user-config", "--color", "never", "-C", str(tmp),
                   "--output-schema", str(tmp / "schema.json"), "-o", str(tmp / "out.json")]
            for i, im in enumerate(images):
                (tmp / f"view{i}.png").write_bytes(_png(im))
                cmd += ["-i", str(tmp / f"view{i}.png")]
            cmd.append("-")
            t0 = time.monotonic()
            try:
                r = subprocess.run(cmd, input=text, text=True, capture_output=True, timeout=timeout)
                o = tmp / "out.json"
                if r.returncode == 0 and o.exists():
                    q = json.loads(o.read_text())
                    m = re.search(r"tokens used\s+([\d,]+)", r.stdout + r.stderr)
                    q.update(seconds=time.monotonic() - t0, tries=k + 1, tokens=int(m[1].replace(",", "")) if m else None)
                    if log:
                        with open(log, "a") as f:
                            f.write(json.dumps(dict(tag=tag, prompt=text, reply=q)) + "\n")
                    return q
                err = (r.stderr or r.stdout)[-800:]
            except (subprocess.TimeoutExpired, ValueError, KeyError) as e:
                err = repr(e)[-800:]
        if re.search(r"usage limit|rate limit|quota", err, re.I) and k >= 2:
            time.sleep(300)
        time.sleep(5 * (k + 1))
    raise RuntimeError(f"astra failed {tries} times: {err}")
