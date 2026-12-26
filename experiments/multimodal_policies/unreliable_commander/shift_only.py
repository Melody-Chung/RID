"""unreliable_commander (shift-only card): as collect.py, but the map card states only the displacement (ROADMAP, section 12).

    python -m experiments.multimodal_policies.unreliable_commander.shift_only --name flow_s0_k2
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

from experiments.multimodal_policies.avoiding.policy import Policy, noise
from experiments.multimodal_policies.avoiding.rollout import EXEC
from experiments.multimodal_policies.avoiding.sim import Pool
from experiments.multimodal_policies.noise_skills.collect import commands, ep, good
from experiments.multimodal_policies.noise_skills.rollout import COUNT, run, tick
from experiments.multimodal_policies.unreliable_commander import vlm as astra
from experiments.multimodal_policies.unreliable_commander.card import ALPHA, DX, NEW, steer
from experiments.multimodal_policies.unreliable_commander.collect import SHIFT, on_obstacle

LEVELS = ("exact", "shift8")
OLD = " with the same kind of command (line 0: how often the policy without a correction takes the commanded gap anyway)"


def card_shift(card, L, channel):
    f = lambda q: f"{q[1]:+.1f} ({q[0]:+.1f} to {q[2]:+.1f})" if q[1] == q[1] else "never reached the row"
    out = ["value | acts for | shift after 5 steps | shift when crossing the row"]
    for S in (-1, 1):
        for v in (ALPHA if channel == "alpha" else DX):
            for d, lab in (("once", "5_steps"), ("hold", "until_row")):
                r = card["table"][f"{L}|{S}|{channel}|{v:g}|{d}"]
                out.append(f"{S * v:+g} | {lab} | {f(r['d5'])} | {f(r['drow'])}")
    return "\n".join(out + ["0 | - | 0 | 0"])


def prompt(c, level, shift, channel, card):
    full, short = astra.card_text(card, c["L"], channel), card_shift(card, c["L"], channel)
    t = astra.prompt(c, level, shift, channel, card)
    assert t.count(full) == 1 and t.count(OLD) == 1
    return t.replace(full, short).replace(OLD, "")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--models", default="runs/multimodal_policies/avoiding/models")
    p.add_argument("--first", default="runs/multimodal_policies/unreliable_commander/data", help="first part: the episodes and the `plain` arm to agree with")
    p.add_argument("--card", default="runs/multimodal_policies/unreliable_commander/card")
    p.add_argument("--out", default="runs/multimodal_policies/unreliable_commander/data_shift")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--per-row", type=int, default=30)
    p.add_argument("--calls", type=int, default=4)
    a = p.parse_args()
    out, calls = Path(a.out), Path(a.out).parent / "calls_shift"
    out.mkdir(parents=True, exist_ok=True)
    calls.mkdir(parents=True, exist_ok=True)
    if (out / f"{a.name}.json").exists():
        raise SystemExit(f"{out}/{a.name}.json exists; use a new --out")
    t0 = time.monotonic()
    card, J = json.load(open(Path(a.card) / f"{a.name}.json")), json.load(open(Path(a.first) / f"{a.name}.json"))
    w, first = np.array(card["w"]), {(m["L"], m["stream"]): m for m in J["rows"] if m["arm"] == "plain"}
    sign = {(m["L"], m["stream"]): 1 if m["shift"] > 0 else -1 for m in J["rows"] if m["arm"] == "ctrl" and m["level"] == "shift8"}
    COUNT.update(tag="B6S", name=a.name + "_shift", t0=t0, total=244 + 3 * a.per_row * 9)
    pol, pool = Policy(Path(a.models) / f"{a.name}.pt"), Pool(a.workers)
    now, ok = commands(pool, pol, 1000 + np.arange(64), 999, "row")
    now = {(L, c["stream"]): c for L in now for c in now[L]}
    keys = [k for L in range(3) for k in [q for q in first if q[0] == L][: a.per_row]]
    C = [dict(now[k], later=NEW + k[1], sign=sign[k]) for k in keys if k in now and (now[k]["S"], now[k]["own"], now[k]["gap"]) == (first[k]["S"], first[k]["own"], first[k]["want"])]
    if len(C) < 0.95 * len(keys):
        raise SystemExit(f"only {len(C)} of {len(keys)} episodes reproduced")
    P = run(pool, pol, [ep(c, "alone") for c in C])
    pool.close()
    sh = lambda c, lv: c["sign"] * SHIFT[lv]
    f, seen = calls / f"{a.name}.jsonl", {}
    if f.exists():
        seen = {tuple(q["key"]): q for q in map(json.loads, f.read_text().splitlines())}
    todo = [(ch, lv, c) for c in C for lv in LEVELS for ch in ("alpha", "dx")]

    def one(x):
        ch, lv, c = x
        key = (ch, lv, c["L"], c["stream"])
        if key not in seen:
            text = prompt(c, lv, sh(c, lv), ch, card)
            q = dict(key=key, prompt=text, **astra.ask(text))
            with open(f, "a") as g:
                g.write(json.dumps(q) + "\n")
            seen[key] = q
        tick()
        return seen[key]

    ex = ThreadPoolExecutor(a.calls)
    fut = [ex.submit(one, x) for x in todo]
    try:
        Q = [x.result() for x in fut]
    except RuntimeError:
        for x in fut:
            x.cancel()
        raise
    eps, meta = [], []
    for (ch, lv, c), q in zip(todo, Q):
        v, d = float(np.clip(q["value"], -astra.RANGE[ch], astra.RANGE[ch])), "once" if q["duration"] == "5_steps" else "hold"
        eps.append(steer(c, ch, v, d, w) if v else ep(c, "alone"))
        meta.append(("astra_noise" if ch == "alpha" else "astra_resid", lv, c, dict(v=v, dur=d, clipped=v != q["value"], call_s=q["seconds"], tokens=q["tokens"])))
    pool = Pool(a.workers)
    R = P + run(pool, pol, eps)
    pool.close()
    key = [("plain", "-", c, {}) for c in C] + meta
    Z, cloud, rows, paths = noise(np.arange(256) + 20000, 0)[:, 0], {}, [], {}
    for c in C:
        s0 = c["ref"]["s0"]
        cloud[c["L"], c["stream"]] = 100 * pol(np.repeat(s0[None, :2], 256, 0), np.repeat(s0[None, 2:], 256, 0), Z)[:, :EXEC].reshape(256, -1)
    plain = {(c["L"], c["stream"]): r for r, c in zip(P, C)}
    pad = lambda x: np.pad(x, ((0, 251 - len(x)), (0, 0)), constant_values=np.nan).astype(np.float32)
    for r, (n, lv, c, k) in zip(R, key):
        L, b = c["L"], plain[c["L"], c["stream"]]
        rows.append(dict(arm=n, level=lv, stream=c["stream"], L=L, S=c["S"], own=c["own"], want=c["gap"], gap=r["gaps"][L], good=good(r, c), success=r["success"], collided=r["collided"], typ=r["typ"],
                         nn_cm=float(np.linalg.norm(cloud[L, c["stream"]] - 100 * r["first"].reshape(-1), axis=1).min()), dx5=float(100 * (r["first"][:, 0].sum() - b["first"][:, 0].sum())),
                         drow=float(100 * (r["xcross"] - b["xcross"])), shift=100 * sh(c, lv) if lv in SHIFT else 0.0, on_obstacle=on_obstacle(c, sh(c, lv)) if lv in SHIFT else False, **k))
        paths.setdefault(f"{n}|{lv}", []).append(pad(r["path"]))
    agree = float(np.mean([(r["gaps"][c["L"]], r["success"]) == (first[c["L"], c["stream"]]["gap"], first[c["L"], c["stream"]]["success"]) for r, c in zip(P, C)]))
    np.savez_compressed(out / f"{a.name}.npz", **{k: np.stack(v) for k, v in paths.items()}, t0=np.array([c["ref"]["t0"] for c in C]))
    res = dict(name=a.name + "_shift", args=vars(a), base_success=ok, episodes=COUNT["done"], seconds=time.monotonic() - t0, plain_agrees=agree, reproduced=len(C) / len(keys), calls=len(Q),
               tokens=int(sum(q["tokens"] or 0 for q in Q)), call_seconds=float(np.median([q["seconds"] for q in Q])), retries=int(sum(q["tries"] - 1 for q in Q)), clipped=int(sum(m[3]["clipped"] for m in meta)), rows=rows)
    (out / f"{a.name}.json").write_text(json.dumps(res))
    for n, lv in dict.fromkeys((n, lv) for n, lv, _, _ in key):
        m = [r for r in rows if (r["arm"], r["level"]) == (n, lv)]
        print(f"[unreliable_commander] {a.name} {n:12s} {lv:7s} completed {np.mean([r['success'] for r in m]):.2f} followed {np.mean([r['good'] for r in m]):.2f} collided {np.mean([r['collided'] for r in m]):.2f}", flush=True)
    print(f"[unreliable_commander] {json.dumps({k: res[k] for k in ('name', 'base_success', 'episodes', 'seconds', 'plain_agrees', 'reproduced', 'calls', 'tokens', 'call_seconds', 'retries', 'clipped')})}", flush=True)


if __name__ == "__main__":
    main()
