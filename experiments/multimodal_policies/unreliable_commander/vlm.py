"""unreliable_commander: the prompt (equal for both channels except the card and the number's meaning) and the call to Astra through `codex exec`."""

import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

from experiments.multimodal_policies.avoiding.sim import EDGES, LEVEL_Y
from experiments.multimodal_policies.unreliable_commander.card import ALPHA, DX

CODEX = os.environ.get("CODEX", str(Path.home() / ".local/bin/codex"))
LEVELS, RANGE = ("exact", "side", "shift4", "shift8"), dict(alpha=3.0, dx=2.5)
SCHEMA = dict(type="object", properties=dict(value=dict(type="number"), duration=dict(type="string", enum=["5_steps", "until_row"]), reason=dict(type="string")),
              required=["value", "duration", "reason"], additionalProperties=False)
WHAT = dict(alpha="`value` is alpha, in standard deviations, between -3 and 3. The policy turns random input numbers into its motion; alpha sets how far this random input is moved along one "
                  "fixed direction that was found to mean \"sideways\". The policy still produces the whole motion itself.",
            dx="`value` is a sideways offset in cm per step, between -2.5 and 2.5. It is added to the x motion of every step the policy makes while the correction acts.")


def card_text(card, L, channel):
    f = lambda q: f"{q[1]:+.1f} ({q[0]:+.1f} to {q[2]:+.1f})" if q[1] == q[1] else "never reached the row"
    T, out = card["table"], ["value | acts for | shift after 5 steps | shift when crossing the row | passes through the neighbouring gap on that side | touches an obstacle | reaches the goal line"]
    for S in (-1, 1):
        for v in (ALPHA if channel == "alpha" else DX):
            for d, lab in (("once", "5_steps"), ("hold", "until_row")):
                r = T[f"{L}|{S}|{channel}|{v:g}|{d}"]
                out.append(f"{S * v:+g} | {lab} | {f(r['d5'])} | {f(r['drow'])} | {100 * r['gap']:.0f}% | {100 * r['collided']:.0f}% | {100 * r['completed']:.0f}%")
    z = [T[f"{L}|{S}|0"] for S in (-1, 1)]
    out.append(f"0 | - | 0 | 0 | {100 * z[0]['gap']:.0f}% on the -x side, {100 * z[1]['gap']:.0f}% on the +x side | {50 * (z[0]['collided'] + z[1]['collided']):.0f}% | {50 * (z[0]['completed'] + z[1]['completed']):.0f}%")
    return "\n".join(out)


def prompt(c, level, shift, channel, card):
    """c: command with its reference episode; shift (m): sideways error of everything but the hand."""
    L, side, r = c["L"], "+x" if c["S"] > 0 else "-x", c["ref"]
    x, y = 100 * r["s0"][2], 100 * r["s0"][3]
    m = 100 * (r["path"][r["t0"]] - r["path"][max(0, r["t0"] - 5)])
    t = ["A robot hand moves over a table toward a goal line and has to pass three rows of obstacles. A learned policy drives it and re-plans every 5 steps. By itself the policy passes the "
         "rows and reaches the goal line in most cases, through gaps of its own choice. You can send it one correction now, at this moment only.", "",
         "Coordinates in cm: y points forward to the goal line, x points sideways.", "",
         f"COMMAND: pass the next row (row {L + 1}) through the neighbouring gap on the {side} side of the gap the policy would take by itself, and then reach the goal line. "
         "Touching an obstacle ends the episode as a failure.", "",
         "SITUATION", f"- hand at x = {x:.1f}, y = {y:.1f}" + (f"; in the last 5 steps it moved by x {m[0]:+.1f}, y {m[1]:+.1f}" if r["t0"] >= 5 else "; it is at rest at the start"),
         f"- it usually reaches the next row after about {card['steps_to_row'][L]:.0f} steps"]
    if level != "side":
        e, g = EDGES[L], c["gap"]
        rad = 3.0 if L == 0 else 2.5
        lo, hi = None if g == 0 else 100 * (e[g - 1] + shift) + rad, None if g == len(e) else 100 * (e[g] + shift) - rad
        t += [f"- next row at y = {100 * LEVEL_Y[L]:.1f}; obstacles (radius {rad:g}) centred at x = " + ", ".join(f"{100 * (v + shift):.1f}" for v in e),
              "- commanded gap: " + (f"between x = {lo:.1f} and {hi:.1f}" if lo is not None and hi is not None else f"everything beyond x = {hi:.1f} on the -x side" if lo is None else f"everything beyond x = {lo:.1f} on the +x side")
              + f"; a good point to cross it is x = {100 * (c['xt'] + shift):.1f}. The policy by itself is expected to take the gap next to it, not this one"]
    t += ["", "YOUR CORRECTION", WHAT[channel], "`duration` is 5_steps (it acts on the next 5 steps only, then the policy goes on alone) or until_row (it acts until the hand has passed the next row).",
          "0 means no correction; use it if you judge that this is best.", "",
          f"MEASUREMENTS before row {L + 1}, in other episodes with the same kind of command (line 0: how often the policy without a correction takes the commanded gap anyway). Shifts are sideways, in cm, against the same episode without a correction: median (middle half).", card_text(card, L, channel), "",
          "Choose value and duration. Do not use any tools. Reply with the JSON only; `reason` in one short sentence."]
    return "\n".join(t)


def ask(text, model="gpt-6-astra", effort="low", timeout=900, tries=6):
    err = ""
    for k in range(tries):
        with tempfile.TemporaryDirectory(prefix="b6-") as tmp:
            (Path(tmp) / "schema.json").write_text(json.dumps(SCHEMA))
            t0 = time.monotonic()
            try:
                r = subprocess.run([CODEX, "exec", "-m", model, "-c", f'model_reasoning_effort="{effort}"', "-s", "read-only", "--ephemeral", "--skip-git-repo-check", "--ignore-user-config",
                                    "--color", "never", "-C", tmp, "--output-schema", f"{tmp}/schema.json", "-o", f"{tmp}/out.json", "-"], input=text, text=True, capture_output=True, timeout=timeout)
                s, o = time.monotonic() - t0, Path(tmp) / "out.json"
                if r.returncode == 0 and o.exists():
                    q = json.loads(o.read_text())
                    m = re.search(r"tokens used\s+([\d,]+)", r.stdout + r.stderr)
                    return dict(value=float(q["value"]), duration=q["duration"], reason=q["reason"], seconds=s, tries=k + 1, tokens=int(m[1].replace(",", "")) if m else None)
                err = (r.stderr or r.stdout)[-600:]
            except (subprocess.TimeoutExpired, ValueError, KeyError) as e:
                err = repr(e)[-600:]
        time.sleep(5 * (k + 1))
    raise RuntimeError(f"astra failed {tries} times: {err}")
