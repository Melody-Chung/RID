"""noise_skills (map) collection: at the step where the hand passes a row, re-plan with each of K noises and record the gap of the next row.

    python -m experiments.multimodal_policies.noise_skills.collect_map --name flow_s0_k2
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from experiments.multimodal_policies.avoiding.policy import Policy, noise
from experiments.multimodal_policies.avoiding.rollout import EXEC, run
from experiments.multimodal_policies.avoiding.sim import LEVEL_Y, Pool, gaps

LATER = 90000


def pick_states(base, per):
    S = [dict(L=0, inc=[], prev=[], stream=-1, own=-1)]
    for L in (1, 2):
        g = {}
        for r in base:
            g.setdefault(tuple(r["gaps"][:L]), []).append(r)
        keys, i, ch = sorted(g), 0, []
        while len(ch) < per and any(g.values()):
            k = keys[i % len(keys)]
            i += 1
            if g[k]:
                ch.append(g[k].pop(0))
        for r in ch:
            t = int(np.argmax(r["path"][:, 1] >= LEVEL_Y[L - 1]))
            S.append(dict(L=L, inc=np.diff(r["des"][: t + 1].astype(np.float64), axis=0).tolist(), prev=list(r["gaps"][:L]), stream=int(r["stream"]), own=int(r["gaps"][L])))
    return S


def rollouts(pool, pol, eps, max_t=250, name=""):
    out, slots, nxt = [None] * len(eps), [None] * len(pool), 0
    t0 = last = time.monotonic()
    while True:
        if time.monotonic() - last > 15:                         # progress line
            last = time.monotonic()
            print(f"[noise_skills] {name} {nxt - sum(s is not None for s in slots)} {len(eps)} {last - t0:.0f}", flush=True)
        new = [i for i, s in enumerate(slots) if s is None][: len(eps) - nxt]
        if new:
            for i, r in zip(new, pool.map("reset", [()] * len(new), new)):
                slots[i] = dict(e=eps[nxt], i=nxt, des=np.array(r["des"]), cur=np.array(r["cur"]), path=[np.array(r["cur"])], t=0, c=0, dead=False)
                nxt += 1
            pre = [i for i in new if slots[i]["e"]["inc"]]
            if pre:
                for i, r in zip(pre, pool.map("steps", [(slots[i]["e"]["inc"], False) for i in pre], pre)):
                    s = slots[i]
                    s["path"] += [np.array(c) for c in r["cur"]]
                    s["des"], s["cur"], s["t"], s["dead"] = np.array(r["des"][-1]), np.array(r["cur"][-1]), len(r["cur"]), r["done"]
            for i in new:
                s = slots[i]
                s["s0"] = np.concatenate([s["des"], s["cur"]])
                if s["dead"]:
                    out[s["i"]] = dict(valid=False, s0=s["s0"])
                    slots[i] = None
        act = [i for i, s in enumerate(slots) if s is not None]
        if not act:
            if nxt >= len(eps):
                return out
            continue
        Z = []
        for i in act:
            s = slots[i]
            e = s["e"]
            Z.append(e["z"] if (s["c"] == 0 or (e["held"] and s["cur"][1] < LEVEL_Y[e["L"]])) else noise([e["later"]], s["c"])[0, 0])
        A = pol(np.array([slots[i]["des"] for i in act]), np.array([slots[i]["cur"] for i in act]), np.array(Z))
        send = [(A[j, :EXEC][: max_t - slots[i]["t"]].tolist(), False) for j, i in enumerate(act)]
        for i, r in zip(act, pool.map("steps", send, act)):
            s, n = slots[i], len(r["cur"])
            s["path"] += [np.array(c) for c in r["cur"]]
            s["des"], s["cur"], s["t"], s["c"] = np.array(r["des"][-1]), np.array(r["cur"][-1]), s["t"] + n, s["c"] + 1
            if r["done"] or s["t"] >= max_t:
                P, L = np.array(s["path"]), s["e"]["L"]
                j = np.flatnonzero(P[:, 1] >= LEVEL_Y[L])
                out[s["i"]] = dict(valid=True, s0=s["s0"], gaps=gaps(P), success=bool(r["success"]), collided=bool(r["done"] and not r["success"] and not r["timeout"]),
                                   xcross=float(P[j[0], 0]) if len(j) else np.nan, path=P.astype(np.float32))
                slots[i] = None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--models", default="runs/multimodal_policies/avoiding/models")
    p.add_argument("--out", default="runs/multimodal_policies/noise_skills/map/data")
    p.add_argument("--k", type=int, default=128)
    p.add_argument("--per", type=int, default=6)
    p.add_argument("--workers", type=int, default=22)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / f"{a.name}.json").exists():
        raise SystemExit(f"{out}/{a.name}.json exists; use a new --out")
    pol, pool, t0 = Policy(Path(a.models) / f"{a.name}.pt"), Pool(a.workers), time.monotonic()
    base = [r for r in run(pool, pol, [dict(stream=s) for s in range(60)]) if r["success"]]
    S = pick_states(base, a.per)
    Z = noise(np.arange(a.k) + 80000, 0)[:, 0]
    eps = []
    for sid, st in enumerate(S):
        for mode, held in ((0, False), (1, True)):
            eps += [dict(sid=sid, L=st["L"], inc=st["inc"], z=Z[k], k=k, held=held, later=LATER, mode=mode) for k in range(a.k)]
        eps += [dict(sid=sid, L=st["L"], inc=st["inc"], z=Z[k], k=k, held=False, later=LATER + 1 + j, mode=2) for k in range(a.k // 4) for j in range(4)]
    R = rollouts(pool, pol, eps, name=a.name)
    pool.close()
    v = np.array([r["valid"] for r in R])
    pad = lambda r: np.pad(r["path"], ((0, 251 - len(r["path"])), (0, 0)), constant_values=np.nan) if r["valid"] else np.full((251, 2), np.nan, np.float32)
    g = lambda key, d: np.array([r[key] if r["valid"] else d for r in R])
    s0, sid = np.array([r["s0"] for r in R]), np.array([e["sid"] for e in eps])
    spread = float(1000 * max(np.abs(s0[sid == s] - np.median(s0[sid == s], 0)).max() for s in range(len(S))))
    np.savez_compressed(out / f"{a.name}.npz", Z=Z.reshape(a.k, -1), sid=sid, L=np.array([e["L"] for e in eps]), mode=np.array([e["mode"] for e in eps]),
                        k=np.array([e["k"] for e in eps]), later=np.array([e["later"] for e in eps]), valid=v, gaps=g("gaps", [-1, -1, -1]), success=g("success", False),
                        collided=g("collided", False), xcross=g("xcross", np.nan), paths=np.stack([pad(r) for r in R]).astype(np.float32), s0=s0,
                        st_L=np.array([s["L"] for s in S]), st_own=np.array([s["own"] for s in S]), st_stream=np.array([s["stream"] for s in S]))
    info = dict(name=a.name, args=vars(a), base_success=len(base) / 60, states=len(S), episodes=len(eps), valid=float(v.mean()), state_spread_mm=spread, seconds=time.monotonic() - t0)
    (out / f"{a.name}.json").write_text(json.dumps(info, indent=1))
    print(f"[noise_skills] {json.dumps(info)}", flush=True)


if __name__ == "__main__":
    main()
