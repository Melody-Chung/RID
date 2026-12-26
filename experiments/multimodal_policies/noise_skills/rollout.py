"""noise_skills closed loop: replay to the decision point, steer until the next row is passed, finish alone. Workers do not wait for each other.

Episode dict: inc (increments replayed first), L (next row) or None, later (noise stream of the policy itself), protocol hold / once, and one of
  z (16, 2) held noise;  push (32,) vector w and c: own noise with its component along w set to c;  dx signed m per step;  xt, u: feedback controller
"""

import pickle
import select
import time

import numpy as np

from experiments.multimodal_policies.avoiding.policy import noise
from experiments.multimodal_policies.avoiding.rollout import EXEC, set_component
from experiments.multimodal_policies.avoiding.sim import LEVEL_Y, gaps

COUNT = dict(done=0, total=0, name="", t0=time.monotonic(), last=0.0)


def tick():
    COUNT["done"] += 1
    t = time.monotonic()
    if t - COUNT["last"] > 15:                                  # progress line
        COUNT["last"] = t
        print(f"[{COUNT.get('tag', 'B5')}-P] {COUNT['name']} {COUNT['done']} {COUNT['total']} {t - COUNT['t0']:.0f}", flush=True)


def finish(s, r):
    P, e = np.array(s["path"]), s["e"]
    L = e.get("L")
    j = np.flatnonzero(P[:, 1] >= LEVEL_Y[L]) if L is not None else []
    tick()
    return dict(success=bool(r["success"]), collided=bool(r["done"] and not r["success"] and not r["timeout"]), gaps=gaps(P), path=P.astype(np.float32),
                des=np.array(s["dpath"], np.float32), t0=s["t0"], cmd=np.array(s["cmd"], int), xcross=float(P[j[0], 0]) if len(j) else np.nan,
                first=s["first"], s0=s["s0"], typ=s["typ"], img=s["img"])


def run(pool, pol, eps, render=False, max_t=250):
    out, slot, nxt, left = [None] * len(eps), {}, 0, len(eps)
    fd = {p.stdout.fileno(): i for i, p in enumerate(pool.w)}

    def send(i, cmd, args):
        pickle.dump((cmd, args), pool.w[i].stdin, 4)
        pool.w[i].stdin.flush()

    def start(i):
        nonlocal nxt
        if nxt < len(eps):
            slot[i] = dict(e=eps[nxt], i=nxt, stage="reset")
            nxt += 1
            send(i, "reset", ())
        else:
            slot.pop(i, None)

    for i in range(len(pool)):
        start(i)
    ready = []
    while left:
        busy = [f for f, i in fd.items() if i in slot and i not in ready]
        got = select.select(busy, [], [], 0 if ready else 60)[0] if busy else []
        for f in got:
            i = fd[f]
            s = slot[i]
            ok, r = pickle.load(pool.w[i].stdout)
            if not ok:
                raise RuntimeError(r)
            if s["stage"] == "reset":
                s.update(des=np.array(r["des"]), cur=np.array(r["cur"]), path=[np.array(r["cur"])], dpath=[np.array(r["des"])], cmd=[], t=0, c=0, t0=0, first=None, typ=None, img=[], on=False)
                if s["e"].get("inc"):
                    s["stage"] = "replay"
                    send(i, "steps", (s["e"]["inc"], render))
                    continue
                s["s0"] = np.concatenate([s["des"], s["cur"]])
            else:
                n = len(r["cur"])
                s["path"] += [np.array(c) for c in r["cur"]]
                s["dpath"] += [np.array(c) for c in r["des"]]
                s["cmd"] += [int(s["on"])] * n
                s["img"] += r["img"]
                s["des"], s["cur"], s["t"] = np.array(r["des"][-1]), np.array(r["cur"][-1]), s["t"] + n
                if s["stage"] == "replay":
                    s["t0"], s["s0"] = n, np.concatenate([s["des"], s["cur"]])
                else:
                    s["c"] += 1
                if r["done"] or s["t"] >= max_t:
                    out[s["i"]] = finish(s, r)
                    left -= 1
                    start(i)
                    continue
            s["stage"] = "run"
            ready.append(i)
        if got or not ready:
            if len(ready) < 8 and got:
                continue                                        # let a few more arrive before using the GPU
            if not ready:
                continue
        Z = []
        for i in ready:
            s = slot[i]
            e = s["e"]
            L = e.get("L")
            s["on"] = bool(L is not None and e.get("arm", "alone") != "alone" and s["cur"][1] < LEVEL_Y[L] and (e.get("protocol", "hold") == "hold" or s["c"] == 0))
            z = noise([e["later"]], s["c"])[0, 0]
            if s["on"] and e.get("z") is not None:
                z = np.asarray(e["z"], np.float32).reshape(16, 2)
            if s["on"] and e.get("push") is not None:
                z = set_component(z, e["push"], e["c"])
            if s["typ"] is None:
                s["typ"] = float((z ** 2).mean())
            Z.append(z)
        A = pol(np.array([slot[i]["des"] for i in ready]), np.array([slot[i]["cur"] for i in ready]), np.array(Z))
        for j, i in enumerate(ready):
            s = slot[i]
            e, x = s["e"], A[j, :EXEC].copy()
            if s["on"] and e.get("dx"):
                x[:, 0] += e["dx"]
            if s["on"] and e.get("u"):
                d = s["des"][0]
                for q in range(EXEC):
                    x[q, 0] += float(np.clip(0.5 * (e["xt"] - d), -e["u"], e["u"]))
                    d += x[q, 0]
            if s["first"] is None:
                s["first"] = x.copy()
            send(i, "steps", (x[: max_t - s["t"]].tolist(), render))
        ready = []
    return out
