"""unreliable_commander S2-S4: the test of one training: Astra (one call per command) sets alpha or a residual at four information levels, plus the arms without a model.

    python -m experiments.multimodal_policies.unreliable_commander.collect --name flow_s0_k2

Every call is appended to <out>/../calls/<name>.jsonl and is reused when the run is started again.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

from experiments.multimodal_policies.avoiding.policy import Policy, noise
from experiments.multimodal_policies.avoiding.rollout import EXEC, set_component
from experiments.multimodal_policies.avoiding.sim import EDGES, Pool
from experiments.multimodal_policies.noise_skills.collect import commands, ep, good
from experiments.multimodal_policies.noise_skills.rollout import COUNT, run, tick
from experiments.multimodal_policies.unreliable_commander.vlm import LEVELS, RANGE, ask, prompt
from experiments.multimodal_policies.unreliable_commander.card import ALPHA, NEW, steer

SHIFT = dict(exact=0.0, side=0.0, shift4=0.04, shift8=0.08)


def on_obstacle(c, shift):
    """Is the shifted target inside an obstacle of the row (radius 3 / 2.5 cm)?"""
    return bool(min(abs(c["xt"] + shift - x) for x in EDGES[c["L"]]) < (0.03 if c["L"] == 0 else 0.025))


def h_card(pol, card, w, test, seed):
    """Forward pass only: displacement of the first 5 steps at the test decision points against the card's median."""
    z, rows = noise(np.arange(16) + 40000 + 100 * seed, 0)[:, 0], []
    for L in test:
        for c in test[L]:
            s = np.repeat(c["ref"]["s0"][None], 16, 0)
            f = lambda q: 100 * pol(s[:, :2], s[:, 2:], q)[:, :EXEC, 0].sum(1)
            own = f(z)
            for v in ALPHA:
                d = f(np.stack([set_component(q, w, c["S"] * v) for q in z])) - own
                pred = card["table"][f"{L}|{c['S']}|alpha|{v:g}|once"]["d5"][1]
                rows.append(dict(L=L, S=c["S"], alpha=v, right=float((np.sign(d) == c["S"]).mean()), err=float(np.median(np.abs(d - pred))), d=float(np.median(d)), pred=pred))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--models", default="runs/multimodal_policies/avoiding/models")
    p.add_argument("--b5", default="runs/multimodal_policies/noise_skills/skills/data")
    p.add_argument("--card", default="runs/multimodal_policies/unreliable_commander/card")
    p.add_argument("--out", default="runs/multimodal_policies/unreliable_commander/data")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--workers2", type=int, default=10, help="for the Astra arms; the next map card may run at the same time")
    p.add_argument("--per-row", type=int, default=30)
    p.add_argument("--calls", type=int, default=4, help="Astra calls at a time; at 6 the account answers 429 (wait 42 s) to about half of the calls, at 4 to none")
    p.add_argument("--llm-model", default="gpt-6-astra")
    p.add_argument("--effort", default="low")
    a = p.parse_args()
    out, calls = Path(a.out), Path(a.out).parent / "calls"
    out.mkdir(parents=True, exist_ok=True)
    calls.mkdir(parents=True, exist_ok=True)
    if (out / f"{a.name}.json").exists():
        raise SystemExit(f"{out}/{a.name}.json exists; use a new --out")
    t0, seed = time.monotonic(), int(a.name.split("_s")[1][0])
    card, J5 = json.load(open(Path(a.card) / f"{a.name}.json")), json.load(open(Path(a.b5) / f"{a.name}.json"))
    w = np.array(card["w"])
    COUNT.update(tag="B6", name=a.name + "_test", t0=t0, total=244 + 3 * a.per_row * (20 + 8))
    pol, pool = Policy(Path(a.models) / f"{a.name}.pt"), Pool(a.workers)
    # noise_skills's own episode list, matched by (stream, row): an episode can flip at the edge of a float (batch order), so never compare by position
    now, ok = commands(pool, pol, 1000 + np.arange(64), 999, "row")
    now = {(c["stream"], L): c for L in now for c in now[L]}
    b5 = [(m["stream"], m["L"], (m["S"], m["own"], m["want"])) for m in J5["arms"]["alone"]]
    match = [(s, L) in now and (now[s, L]["S"], now[s, L]["own"], now[s, L]["gap"]) == v for s, L, v in b5]
    same = float(np.mean(match))
    if same < 0.95:
        raise SystemExit(f"test episodes differ from noise_skills ({same:.2f} equal)")
    test = {L: [now[s, l] for (s, l, _), q in zip(b5, match) if q and l == L][: a.per_row] for L in range(3)}
    n_seen, C = {}, []
    for L in range(3):
        for c in test[L]:
            k = (L, c["S"])
            n_seen[k] = n_seen.get(k, 0) + 1
            C.append(dict(c, later0=c["later"], later=NEW + c["stream"], sign=1 if (n_seen[k] + seed) % 2 else -1))
    sh = lambda c, lv: c["sign"] * SHIFT[lv]
    # ---- Astra, in the background while the arms without a model run
    f, seen = calls / f"{a.name}.jsonl", {}
    if f.exists():
        seen = {tuple(q["key"]): q for q in map(json.loads, f.read_text().splitlines())}
    todo = [(ch, lv, c) for c in C for lv in LEVELS for ch in ("alpha", "dx")]

    def one(x):
        ch, lv, c = x
        key = (ch, lv, c["L"], c["stream"])
        if key not in seen:
            text = prompt(c, lv, sh(c, lv), ch, card)
            q = dict(key=key, prompt=text, **ask(text, a.llm_model, a.effort))
            with open(f, "a") as g:
                g.write(json.dumps(q) + "\n")
            seen[key] = q
        tick()
        return seen[key]

    ex = ThreadPoolExecutor(a.calls)
    fut = [ex.submit(one, x) for x in todo]
    eps, key = [], []

    def add(arm, lv, c, e, **k):
        eps.append(e)
        key.append((arm, lv, c, k))

    for c in C:
        k, s = f"{c['L']}|{c['S']}", J5["settings"]
        add("replay", "-", c, dict(ep(c, "alone"), later=c["later0"]))
        add("fresh_b5", "-", c, dict(ep(c, "fresh", z=np.random.default_rng([seed, c["stream"], c["L"], 11]).standard_normal(32)), later=c["later0"]))
        add("plain", "-", c, ep(c, "alone"))
        add("push", "-", c, steer(c, "alpha", c["S"] * s[f"push|{k}"], "hold", w), v=c["S"] * s[f"push|{k}"])
        for n, d in (("res_hold", "hold"), ("res_once", "once")):
            add(n, "-", c, steer(c, "dx", c["S"] * s[f"{n}|{k}"], d, w), v=c["S"] * s[f"{n}|{k}"])
        for lv in ("exact", "shift4", "shift8"):
            v = float(np.clip(100 * (c["xt"] + sh(c, lv) - c["ref"]["s0"][0]) / card["steps_to_row"][c["L"]], -RANGE["dx"], RANGE["dx"]))
            add("rule_resid", lv, c, steer(c, "dx", v, "hold", w), v=v)
            add("ctrl", lv, c, ep(c, "ctrl", xt=c["xt"] + sh(c, lv), u=0.0125))
    R = run(pool, pol, eps)
    print(f"[unreliable_commander] {a.name} arms without a model done, {time.monotonic() - t0:.0f}s; Astra calls done {sum(x.done() for x in fut)} of {len(fut)}", flush=True)
    pool.close()                                                 # free the memory while Astra answers; run.sh starts the next map card now
    (out / f"{a.name}.waiting").write_text("")
    try:
        Q = [x.result() for x in fut]
    except RuntimeError:
        for x in fut:
            x.cancel()
        raise
    n0 = len(eps)
    for (ch, lv, c), q in zip(todo, Q):
        v = float(np.clip(q["value"], -RANGE[ch], RANGE[ch]))
        d = "once" if q["duration"] == "5_steps" else "hold"
        add("astra_noise" if ch == "alpha" else "astra_resid", lv, c, steer(c, ch, v, d, w) if v else ep(c, "alone"), v=v, dur=d, clipped=v != q["value"], call_s=q["seconds"], tokens=q["tokens"])
    pool = Pool(a.workers2)
    R += run(pool, pol, eps[n0:])
    pool.close()
    # ---- outcomes
    Z, cloud = noise(np.arange(256) + 20000, 0)[:, 0], {}
    for c in C:
        s0 = c["ref"]["s0"]
        cloud[c["L"], c["stream"]] = 100 * pol(np.repeat(s0[None, :2], 256, 0), np.repeat(s0[None, 2:], 256, 0), Z)[:, :EXEC].reshape(256, -1)
    plain = {(c["L"], c["stream"]): r for r, (n, _, c, _) in zip(R, key) if n == "plain"}
    rows, paths = [], {}
    pad = lambda x: np.pad(x, ((0, 251 - len(x)), (0, 0)), constant_values=np.nan).astype(np.float32)
    for r, (n, lv, c, k) in zip(R, key):
        L, b = c["L"], plain[c["L"], c["stream"]]
        rows.append(dict(arm=n, level=lv, stream=c["stream"], L=L, S=c["S"], own=c["own"], want=c["gap"], gap=r["gaps"][L], good=good(r, c), success=r["success"], collided=r["collided"], typ=r["typ"],
                         nn_cm=float(np.linalg.norm(cloud[L, c["stream"]] - 100 * r["first"].reshape(-1), axis=1).min()), dx5=float(100 * (r["first"][:, 0].sum() - b["first"][:, 0].sum())),
                         drow=float(100 * (r["xcross"] - b["xcross"])), shift=100 * sh(c, lv) if lv in SHIFT else 0.0, on_obstacle=on_obstacle(c, sh(c, lv)) if lv in SHIFT else False, **k))
        paths.setdefault(f"{n}|{lv}", []).append(pad(r["path"]))
    T = lambda n: [(r, c) for r, (m, _, c, _) in zip(R, key) if m == n]
    diff = float(1000 * max(np.abs(r["path"][: (m := min(len(r["path"]), len(c["ref"]["path"])))] - c["ref"]["path"][:m]).max() for r, c in T("replay")))
    old = {(m["stream"], m["L"]): m for m in J5["arms"]["fresh"]}
    agree = float(np.mean([(r["gaps"][c["L"]], r["success"]) == (old[c["stream"], c["L"]]["gap"], old[c["stream"], c["L"]]["success"]) for r, c in T("fresh_b5")]))
    np.savez_compressed(out / f"{a.name}.npz", **{k: np.stack(v) for k, v in paths.items()}, t0=np.array([c["ref"]["t0"] for c in C]))
    tok = [q["tokens"] for q in Q if q["tokens"]]
    res = dict(name=a.name + "_test", args=vars(a), base_success=ok, episodes=COUNT["done"], seconds=time.monotonic() - t0, same_commands_b5=same, repeat_diff_mm=diff, fresh_agrees_b5=agree,
               calls=len(Q), tokens=int(sum(tok)), call_seconds=float(np.median([q["seconds"] for q in Q])), retries=int(sum(q["tries"] - 1 for q in Q)), clipped=int(sum(r.get("clipped", False) for r in rows)),
               h_card=h_card(pol, card, w, test, seed), rows=rows)
    (out / f"{a.name}.json").write_text(json.dumps(res))
    for n, lv in dict.fromkeys((n, lv) for n, lv, _, _ in key):
        m = [r for r in rows if (r["arm"], r["level"]) == (n, lv)]
        print(f"[unreliable_commander] {a.name} {n:12s} {lv:7s} completed {np.mean([r['success'] for r in m]):.2f} followed {np.mean([r['good'] for r in m]):.2f} collided {np.mean([r['collided'] for r in m]):.2f}", flush=True)
    print(f"[unreliable_commander] {json.dumps({k: res[k] for k in ('name', 'base_success', 'episodes', 'seconds', 'repeat_diff_mm', 'fresh_agrees_b5', 'calls', 'tokens', 'call_seconds', 'retries', 'clipped')})}", flush=True)


if __name__ == "__main__":
    main()
