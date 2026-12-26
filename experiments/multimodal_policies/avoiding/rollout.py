"""avoiding closed loop: episodes of D3IL Avoiding with a command arm, run on a pool of simulator workers.

An episode is a dict. Always: stream (noise stream). For a command: L (row 0-2), timing ("early" / "late"), S (+1 / -1 in x),
xt (x of the commanded gap), arm, until ("pass": every chunk until the hand has passed the row; "first": one chunk).
  alone    no command; with alt = another stream, the noise comes from that stream from the command point on
  noise    the noise component along S * w is set to c (w: unit direction in noise space that moves the hand toward +x)
  random   the same along a random unit direction (one per episode)
  best8    8 noises (the first is the episode's own): the chunk whose end point is closest to xt
  jump     desired x += S * d in the first executed step of the chunk
  ramp     desired x += S * d / 5 in each executed step
  ctrl     every executed step: x increment += clip(0.5 * (xt - desired x), +-d)
"""

import numpy as np

from experiments.multimodal_policies.avoiding.policy import noise
from experiments.multimodal_policies.avoiding.sim import LEVEL_Y, gaps

EXEC = 5
LEAD = dict(early=(0.19, 0.16, 0.16), late=(0.10, 0.10, 0.10))    # command starts when the row is this close (m)


def set_component(z, w, v):
    """z (16, 2), w (32,) unit, v float -> z with component v along w."""
    f = z.reshape(-1)
    return (f + (v - f @ w) * w).reshape(z.shape).astype(np.float32)


def _start(e, r):
    return dict(e=e, des=np.array(r["des"]), cur=np.array(r["cur"]), t=0, k=0, trig=None, ncmd=0, path=[np.array(r["cur"])],
                dpath=[np.array(r["des"])], cmd=[], first=None, img=[])


def _finish(s, r):
    e, P = s["e"], np.array(s["path"])
    return dict(stream=e["stream"], success=bool(r["success"]), timeout=bool(r["timeout"]), collided=bool(r["done"] and not r["success"] and not r["timeout"]),
                steps=s["t"], bits=r["bits"], gaps=gaps(P), path=P.astype(np.float32), des=np.array(s["dpath"], np.float32), trig=s["trig"],
                ncmd=s["ncmd"], cmd=np.array(s["cmd"], int), first=s["first"], img=s["img"])


def run(pool, pol, eps, w=None, render=False, max_t=250):
    """eps: list of episode dicts -> list of results in the same order. Workers take a new episode as soon as theirs ends."""
    out, slots, nxt = [None] * len(eps), [None] * len(pool), 0
    while True:
        new = [i for i, s in enumerate(slots) if s is None][: len(eps) - nxt]
        if new:
            for i, r in zip(new, pool.map("reset", [()] * len(new), new)):
                slots[i] = _start(dict(eps[nxt], _i=nxt), r)
                nxt += 1
        act = [i for i, s in enumerate(slots) if s is not None]
        if not act:
            return out
        Z, on = [], []
        for i in act:
            s = slots[i]
            e = s["e"]
            L = e.get("L")
            if L is not None and s["trig"] is None and LEVEL_Y[L] - s["cur"][1] <= LEAD[e["timing"]][L]:
                s["trig"] = dict(t=s["t"], k=s["k"], des=s["des"].copy(), cur=s["cur"].copy(), dist=float(LEVEL_Y[L] - s["cur"][1]))
            a = bool(s["trig"] is not None and s["cur"][1] < LEVEL_Y[L] and (e.get("until", "pass") == "pass" or s["ncmd"] == 0))
            st = e["alt"] if (e.get("alt") is not None and s["trig"] is not None) else e["stream"]
            z = noise([st], s["k"])[0, 0]
            arm = e.get("arm", "alone")
            if a and arm in ("noise", "random"):
                d = w if arm == "noise" else (lambda r: r / np.linalg.norm(r))(np.random.default_rng([int(e["stream"]), 999]).standard_normal(z.size))
                z = set_component(z, e["S"] * d, e["c"])
            Z.append(z)
            on.append(a)
        des, cur = np.array([slots[i]["des"] for i in act]), np.array([slots[i]["cur"] for i in act])
        A = pol(des, cur, np.array(Z))
        b8 = [j for j, i in enumerate(act) if on[j] and slots[i]["e"].get("arm") == "best8"]
        if b8:
            Z8 = np.concatenate([noise([slots[act[j]]["e"]["stream"]], slots[act[j]]["k"], 8)[0] for j in b8])
            A8 = pol(np.repeat(des[b8], 8, 0), np.repeat(cur[b8], 8, 0), Z8).reshape(len(b8), 8, -1, 2)
            for q, j in enumerate(b8):
                m = int(np.abs(des[j, 0] + A8[q, :, :, 0].sum(1) - slots[act[j]]["e"]["xt"]).argmin())
                A[j], Z[j] = A8[q, m], Z8[q * 8 + m]
        send = []
        for j, i in enumerate(act):
            s = slots[i]
            e, x = s["e"], A[j, :EXEC].copy()
            if on[j]:
                arm, S, d = e.get("arm", "alone"), e.get("S", 0), e.get("d", 0.0)
                if arm == "jump":
                    x[0, 0] += S * d
                elif arm == "ramp":
                    x[:, 0] += S * d / EXEC
                elif arm == "ctrl":
                    dx = s["des"][0]
                    for q in range(EXEC):
                        x[q, 0] += float(np.clip(0.5 * (e["xt"] - dx), -d, d))
                        dx += x[q, 0]
                if s["first"] is None:
                    s["first"] = dict(exec=x.copy(), typ=float((Z[j] ** 2).mean()))
                s["ncmd"] += 1
            s["on"] = on[j]
            send.append((x[: max_t - s["t"]].tolist(), render))
        for i, r in zip(act, pool.map("steps", send, act)):
            s, n = slots[i], len(r["cur"])
            s["path"] += [np.array(c) for c in r["cur"]]
            s["dpath"] += [np.array(c) for c in r["des"]]
            s["cmd"] += [int(s["on"])] * n
            s["img"] += r["img"]
            s["des"], s["cur"], s["t"], s["k"] = np.array(r["des"][-1]), np.array(r["cur"][-1]), s["t"] + n, s["k"] + 1
            if r["done"] or s["t"] >= max_t:
                out[s["e"]["_i"]] = _finish(s, r)
                slots[i] = None
