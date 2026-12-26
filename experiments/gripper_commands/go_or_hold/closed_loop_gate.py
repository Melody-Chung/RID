"""go_or_hold part B, gate B0: pi0.5-DROID alone in the DROID-like LIBERO scene (sim_droid.py). Does it reach and lift the object, and how often does it hold?

  python -m experiments.gripper_commands.go_or_hold.closed_loop_gate --out runs/gripper_commands/go_or_hold/b0 --sim-python PY --episodes 10
The environment variables are set by run.sh. One JSON row per episode (resumable), GIFs of every episode, summary.md.
"""

import argparse
import json
from pathlib import Path
import pickle
import struct
import subprocess
import sys
import time

import numpy as np

from rid.deps import DROID

CKPT = DROID / "pi05_droid"
K, EXEC = 16, 8


def send(f, x):
    b = pickle.dumps(x, protocol=4)
    f.write(struct.pack("<Q", len(b)) + b)
    f.flush()


def recv(f):
    h = f.read(8)
    if len(h) < 8:
        raise RuntimeError("simulator closed; see sim.log")
    return pickle.loads(f.read(struct.unpack("<Q", h)[0]))   # private pipe to our own child


def plain(x):
    """NumPy 1 <-> 2 safe: arrays travel as (dtype, shape, bytes)."""
    if isinstance(x, np.ndarray):
        return ("__nd__", x.dtype.str, x.shape, np.ascontiguousarray(x).tobytes())
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    return x


def unplain(x):
    if isinstance(x, tuple) and len(x) == 4 and x[0] == "__nd__":
        return np.frombuffer(x[3], np.dtype(x[1])).reshape(x[2]).copy()
    if isinstance(x, dict):
        return {k: unplain(v) for k, v in x.items()}
    return x


def serve(suite, task, side):
    out, sys.stdout = sys.stdout.buffer, sys.stderr
    from experiments.gripper_commands.go_or_hold.sim_droid import DroidSim
    S = DroidSim(suite, task, side=side)
    send(out, S.task.language)
    while True:
        try:
            cmd, arg = recv(sys.stdin.buffer)
        except RuntimeError:
            return
        if cmd == "reset":
            S.env.seed(arg[0])
            S.reset(*arg)
            send(out, plain(S.state()))
        else:
            fr, hands = [], []
            for a in unplain(arg):
                S.step(a)
                s = S.state()
                fr.append(np.concatenate([s["front"], s["wrist"]], 1))
                hands.append(s["hand"])
                if s["success"]:
                    break
            send(out, dict(state=plain(s), frames=plain(np.stack(fr)[::4]), hands=plain(np.stack(hands))))


class Sim:
    def __init__(self, py, suite, task, log, side="left"):
        self.log = open(log, "w")
        self.p = subprocess.Popen([py, "-u", "-m", "experiments.gripper_commands.go_or_hold.closed_loop_gate", "--serve", suite, str(task), side], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log)
        self.language = recv(self.p.stdout)

    def reset(self, seed, target):
        send(self.p.stdin, ("reset", (int(seed), target)))
        return unplain(recv(self.p.stdout))

    def run(self, acts):
        send(self.p.stdin, ("run", plain(np.asarray(acts, np.float64))))
        r = recv(self.p.stdout)
        return unplain(r["state"]), unplain(r["frames"]), unplain(r["hands"])

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=20)


def split(D):
    """Go / hold split of the K sampled displacements (cm), as in part A but on K samples: (is it one, share of go, mask of go)."""
    from experiments.policy_modes.mode_commitment.common import kmeans2
    lab = kmeans2(D)
    if lab.min() == lab.max():
        return False, float("nan"), None
    mu = np.stack([D[lab == k].mean(0) for k in (0, 1)])
    ln = np.linalg.norm(mu, axis=1)
    g = lab == int(ln.argmax())
    return bool(min(g.mean(), 1 - g.mean()) >= .1 and np.linalg.norm(mu[0] - mu[1]) >= 2 and ln.min() / ln.max() < .5), float(g.mean()), g


def main(a):
    from openpi_client import image_tools
    from PIL import Image
    from rid.droid_data import fk
    from rid.droid_backend import DroidBackend, droid_obs
    calib = json.load(open("runs/policy_modes/noise_diversity/finetuned/calib.json"))
    disp = lambda E, q: (fk(q + (np.clip(E[:, :EXEC, :7], -1, 1) * 0.05).sum(1), calib["fk_tool"]) - fk(q, calib["fk_tool"])) * 100
    a.out.mkdir(parents=True, exist_ok=True)
    rows = a.out / "rows.jsonl"
    done = {json.loads(x)["seed"] for x in open(rows)} if rows.exists() else set()
    B = DroidBackend("pi05_droid", str(CKPT), K)
    sim = Sim(a.sim_python, a.suite, a.task, a.out / "sim.log", a.side)
    text = a.prompt or sim.language
    first = True
    for seed in range(a.seed, a.seed + a.episodes):
        if seed in done:
            continue
        s, rng, t0 = sim.reset(seed, a.target), np.random.default_rng(seed), time.time()
        tgt0, frames, ch = s["objects"][a.target].copy(), [], []
        small = lambda im: image_tools.resize_with_pad(np.ascontiguousarray(im), 224, 224)
        dmin, lift, t = 9e9, 0.0, 0
        while t < a.max_t and not s["success"]:
            ctx = B.context(droid_obs(small(s["front"]), small(s["wrist"]), s["q"], s["grip"], text))
            Z = rng.standard_normal((K, B.H, B.internal_dim)).astype(np.float32)
            X = B.denoise(ctx, Z)
            if first:
                print(f"[go_or_hold] determinism {float(np.abs(B.denoise(ctx, Z) - X).max()):.2g}", flush=True)
                first = False
            E = np.stack([B.to_env(x, ctx.state) for x in X])
            D = disp(E, s["q"])
            is_split, pgo, g = split(D)
            h0 = s["hand"]
            s, fr, hands = sim.run(E[0, :EXEC])
            frames += list(fr)
            obj = s["objects"][a.target]
            dmin, lift = min(dmin, float(np.linalg.norm(hands - tgt0, axis=1).min() * 100)), max(lift, float(obj[2] - tgt0[2]) * 100)
            ch.append(dict(t=t, split=is_split, pgo=pgo, took_go=None if g is None else bool(g[0]), asked=D[0].tolist(), moved=((s["hand"] - h0) * 100).tolist(), mean=D.mean(0).tolist(), sd=float(np.sqrt(D.var(0).sum())),
                           lift=float(obj[2] - tgt0[2]) * 100, grip_cmd=float(E[0, :EXEC, 7].mean()), grip=s["grip"], grip_share=float((E[:, :EXEC, 7].mean(1) > .5).mean()), hand_obj=float(np.linalg.norm(s["hand"] - obj) * 100)))
            t += EXEC
        r = dict(seed=seed, success=bool(s["success"]), steps=t, dmin_cm=dmin, lift_cm=lift, seconds=time.time() - t0, chunks=ch)
        with open(rows, "a") as f:
            f.write(json.dumps(r) + "\n")
        im = [Image.fromarray(x) for x in frames[::2]]
        im[0].save(a.out / f"ep{seed}.gif", save_all=True, append_images=im[1:], duration=120, loop=0)
        print(f"[go_or_hold] seed {seed}: success={r['success']} steps={t} closest {dmin:.1f} cm, lifted {lift:.1f} cm, go/hold chunks {sum(c['split'] for c in ch)}/{len(ch)}, {r['seconds']:.0f} s", flush=True)
    sim.close()
    report(a)


def report(a):
    R = [json.loads(x) for x in open(a.out / "rows.jsonl")]
    C = [(r, i, c) for r in R for i, c in enumerate(r["chunks"])]
    sp = [c for _, _, c in C if c["split"]]
    still = [np.linalg.norm(c["moved"]) < 1 for _, _, c in C]
    runs = []                                            # lengths of runs of chunks in which the hand moved less than 1 cm
    for r in R:
        n = 0
        for c in r["chunks"] + [None]:
            if c is not None and np.linalg.norm(c["moved"]) < 1:
                n += 1
            elif n:
                runs.append(n)
                n = 0
    stuck, inst, avail = 0, 0, 0                          # DESIGN, rule 3 after A1: 3 or more still chunks in a row before the first lift
    for r in R:
        run, hit = [], False
        for c in r["chunks"] + [None]:
            if c is not None and np.linalg.norm(c["moved"]) < 1 and c.get("lift", 0) < 3:
                run.append(c)
                continue
            if len(run) >= 3:
                hit, inst, avail = True, inst + len(run), avail + sum(x["split"] for x in run)
            run = []
            if c is None or c.get("lift", 0) >= 3:
                break
        stuck += hit
    near, lifted = sum(r["dmin_cm"] <= 5 for r in R), sum(r["lift_cm"] >= 3 for r in R)
    ok = len(R) >= 10 and near >= 5 and lifted >= 2
    dist, up = ", ".join("%.0f" % r["dmin_cm"] for r in R), ", ".join("%.0f" % r["lift_cm"] for r in R)
    T = [f"# go_or_hold B0: pi0.5-DROID alone in the DROID-like LIBERO scene ({a.suite} {a.task})", "",
         f"- episodes {len(R)}; success {sum(r['success'] for r in R)}; hand within 5 cm of the object {near}; object lifted 3 cm {lifted}",
         f"- **gate (>= 5 of 10 near, >= 2 of 10 lifted): {'PASS' if ok else 'FAIL'}**",
         f"- go / hold split (K = {K}) at {len(sp)} of {len(C)} chunks ({len(sp) / max(1, len(C)):.0%}), in {sum(any(c['split'] for c in r['chunks']) for r in R)} episodes; the executed sample was a hold in {sum(not c['took_go'] for c in sp)} of {len(sp)}",
         f"- chunks in which the hand moved less than 1 cm: {np.mean(still):.0%}; runs of such chunks: n {len(runs)}, median {np.median(runs) if runs else 0:.0f}, longest {max(runs, default=0)} (one chunk = {EXEC} steps = 0.53 s)",
         f"- stuck before the first lift (3 or more such chunks in a row): {stuck} of {len(R)} episodes; a go sample exists in {avail} of these {inst} chunks",
         f"- **part B arms: {'RUN' if ok and stuck >= 3 and avail >= inst / 3 else 'DO NOT RUN'}** (gate, >= 3 stuck episodes, go sample in >= 1/3 of the stuck chunks)",
         f"- closest distance per episode, cm: {dist}; lift, cm: {up}"]
    (a.out / "summary.md").write_text("\n".join(T) + "\n")
    json.dump(dict(gate=ok, near=near, lifted=lifted, success=sum(r["success"] for r in R), n=len(R), split_share=len(sp) / max(1, len(C))), open(a.out / "summary.json", "w"))
    print("\n".join(T))


if __name__ == "__main__":
    if "--serve" in sys.argv:
        i = sys.argv.index("--serve")
        serve(sys.argv[i + 1], int(sys.argv[i + 2]), sys.argv[i + 3])
        sys.exit()
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sim-python", required=True)
    p.add_argument("--suite", default="libero_object")
    p.add_argument("--task", type=int, default=0)
    p.add_argument("--target", default="alphabet_soup_1")
    p.add_argument("--prompt", default=None)
    p.add_argument("--side", default="left")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-t", type=int, default=320)
    main(p.parse_args())
