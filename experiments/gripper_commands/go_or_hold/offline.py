"""go_or_hold part A: how accurate is Astra's call through each interface, on the go / hold states of pi0.5-DROID?

  python -m experiments.gripper_commands.go_or_hold.offline build --out runs/gripper_commands/go_or_hold/a1          (CPU: states, history, candidates)
  python -m experiments.gripper_commands.go_or_hold.offline ask   --out runs/gripper_commands/go_or_hold/a1 [--limit 2] [--workers 2]   (Astra calls, resumable)
  python -m experiments.gripper_commands.go_or_hold.offline analyze --out runs/gripper_commands/go_or_hold/a1
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import glob
import json
from pathlib import Path
import threading

import numpy as np

from experiments.gripper_commands.vlm_command.vlm import ask
from experiments.policy_modes.mode_commitment.common import ROOT, Displacer, kmeans2, load_states
from rid.deps import DATA

BACK, H, GO_SCALE, GO_CM, N_MEAN = 15, 8, 2.5, 3.0, 16
IFACES = ("N1", "N4", "R3", "R2")
R = dict(type="string")
VEC = dict(dx=dict(type="number"), dy=dict(type="number"), dz=dict(type="number"), reason=R)
SCHEMA = dict(
    N1=dict(type="object", additionalProperties=False, required=["command", "reason"], properties=dict(command=dict(type="string", enum=["go", "hold"]), reason=R)),
    N4=dict(type="object", additionalProperties=False, required=["option", "reason"], properties=dict(option=dict(type="integer", enum=[1, 2, 3, 4]), reason=R)),
    R3=dict(type="object", additionalProperties=False, required=list(VEC), properties=VEC),
    R2=dict(type="object", additionalProperties=False, required=list(VEC), properties=VEC))


def fmt(v):
    return "(" + ", ".join(f"{float(x):+.1f}" for x in v) + ")"


def prompt(s, iface):
    t = [f"A Franka robot arm on a real table is driven by a learned policy at 15 steps per second. TASK: {s['prompt']}.",
         "You supervise the policy. Decide what the hand should do in the NEXT 8 STEPS (0.53 s). Sometimes the hand should move on, sometimes it should "
         "stay where it is, for example while the fingers close or open.",
         "Robot frame: x forward (away from the robot's base), y to the robot's left, z up; cm.", "",
         "NOW", f"- hand at {fmt(s['hand'])}; 1 second ago at {fmt(s['hand_back'])}",
         f"- gripper: {s['grip']:.0%} closed; 1 second ago {s['grip_back']:.0%} closed", ""]
    t += dict(
        N1=["COMMAND: `go` = the policy carries on with its own motion now; `hold` = the hand stays about where it is for these 8 steps. The policy chooses the "
            "direction, the distance and the gripper by itself."],
        N4=["The policy offers four motions of the hand for these 8 steps (dx, dy, dz in cm):"] + [f"  {i + 1}: {fmt(v)}" for i, v in enumerate(s["options"])] + ["COMMAND: the number of the best one."],
        R3=[f"The policy is about to move the hand by {fmt(s['plan'])} cm in these 8 steps.",
            "COMMAND: a correction (dx, dy, dz) in cm that is added to this motion; (0, 0, 0) leaves it as it is."],
        R2=["COMMAND: the displacement (dx, dy, dz) of the hand in cm over these 8 steps; (0, 0, 0) means the hand stays where it is."])[iface]
    t += ["", "Images: the external camera 1 second ago, the external camera now, the wrist camera now.",
          "Do not use any tools. Reply with the JSON only; `reason` in one short sentence."]
    return "\n".join(t)


def build(out):
    import cv2
    from openpi_client import image_tools
    from rid.droid_data import episode, records
    F = np.load(ROOT / "runs/policy_modes/noise_diversity/finetuned/frames.npz")
    S, disp = load_states("droid"), Displacer("droid")
    hum = (F["logged_cart"][:, H] - F["logged_cart"][:, 0]) * 100
    st = {}
    for i in range(len(S)):
        p = [q for sp in ("dev", "test") if (q := ROOT / f"runs/policy_modes/mode_commitment/pi05_droid/{sp}/s{i:03d}.npz").exists()][0]
        env = np.load(p)["env"].astype(np.float64)
        D, _ = disp(env, S[i])
        lab = kmeans2(D)
        mu = np.stack([D[lab == k].mean(0) for k in (0, 1)])
        ln = np.linalg.norm(mu, axis=1)
        go = int(ln.argmax())
        isgo = lab == go
        if min(isgo.mean(), 1 - isgo.mean()) < .1 or np.linalg.norm(mu[0] - mu[1]) < 2 or ln[1 - go] / ln[go] >= .5:
            continue
        rng = np.random.default_rng(3100 + i)
        o = rng.permutation(512)
        scaled = env[o[4]].copy()
        scaled[:, :7] = np.clip(scaled[:, :7] * GO_SCALE, -1, 1)
        md = D[o[5:5 + N_MEAN]].mean(0)
        st[i] = dict(i=i, ep=int(F["episode"][i]), t=int(F["t"][i]), prompt=str(F["prompt"][i]), D=D.tolist(), isgo=isgo.tolist(), human=hum[i].tolist(),
                     options=D[o[:4]].tolist(), plan=D[o[4]].tolist(), plan_scaled=disp(scaled[None], S[i])[0][0].tolist(), mean_dir=(md / np.linalg.norm(md)).tolist())
    want = {}
    for s in st.values():
        want.setdefault(s["ep"], []).append(s)
    imgs, ep = {}, 0
    for f in sorted(glob.glob(str(DATA / "droid_100_rlds/*.tfrecord*"))):
        for raw in records(f):
            if ep in want:
                e = episode(raw)
                T = len(e["steps/is_first"])
                c = e["steps/observation/cartesian_position"].reshape(T, 6)[:, :3] * 100
                g = e["steps/observation/gripper_position"].reshape(T)
                for s in want[ep]:
                    t, b = s["t"], max(0, s["t"] - BACK)
                    s.update(hand=c[t].tolist(), hand_back=c[b].tolist(), grip=float(g[t]), grip_back=float(g[b]), back=t - b)
                    get = lambda key, k: image_tools.resize_with_pad(cv2.imdecode(np.frombuffer(e[key][k], np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1], 224, 224)
                    x, w = "steps/observation/exterior_image_1_left", "steps/observation/wrist_image_left"
                    imgs[str(s["i"])] = np.stack([get(x, b), get(x, t), get(w, t)])
                    assert np.abs(imgs[str(s["i"])][1].astype(int) - F["front"][s["i"]]).max() == 0, "frame mismatch"
                    assert np.allclose((c[t + H] - c[t]), s["human"], atol=1e-3), "logged motion mismatch"
            ep += 1
    out.mkdir(parents=True, exist_ok=True)
    if (out / "states.json").exists():
        raise SystemExit(f"{out}/states.json exists")
    np.savez_compressed(out / "images.npz", **imgs)
    json.dump(list(st.values()), open(out / "states.json", "w"))
    print(f"[go_or_hold] {len(st)} states, {len(want)} episodes; history shorter than 1 s at {sum(s['back'] < BACK for s in st.values())}")


def run(out, limit, workers):
    S = json.load(open(out / "states.json"))[:limit]
    I = np.load(out / "images.npz")
    I = {k: I[k] for k in I.files}
    rows = out / "rows.jsonl"
    done = {(r["i"], r["iface"]) for r in map(json.loads, open(rows))} if rows.exists() else set()
    todo = [(s, f) for s in S for f in IFACES if (s["i"], f) not in done]
    lock = threading.Lock()

    def one(job):
        s, f = job
        q = ask(prompt(s, f), list(I[str(s["i"])]), SCHEMA[f], tag=f"s{s['i']}-{f}")
        with lock:
            with open(rows, "a") as h:
                h.write(json.dumps(dict(i=s["i"], ep=s["ep"], iface=f, **q)) + "\n")
            print(f"[go_or_hold] s{s['i']} {f} {({k: v for k, v in q.items() if k not in ('reason', 'tries')})}", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))
    print(f"===== go_or_hold a asked {len(todo)}")


def analyze(out):
    S = {s["i"]: s for s in json.load(open(out / "states.json"))}
    A = {}
    for r in map(json.loads, open(out / "rows.jsonl")):
        A.setdefault(r["i"], {})[r["iface"]] = r
    ids = [i for i in S if set(IFACES) <= set(A.get(i, {}))]
    err, near, ang, mah = {}, {}, {}, {}
    for i in ids:
        s, a = S[i], A[i]
        D, go, h = np.array(s["D"]), np.array(s["isgo"]), np.array(s["human"])
        G, L, plan = D[go], D[~go], np.array(s["plan"])
        iC = np.linalg.inv(np.cov(D.T) + 1e-2 * np.eye(3))
        bit = a["N1"]["command"] == "go"
        vec = lambda q: np.array([q["dx"], q["dy"], q["dz"]], float)
        arms = {"policy alone": D, "always go (noise)": G, "always hold (noise)": L, "N1 bit -> noise": G if bit else L,
                "N4 pick of 4 -> noise": np.array(s["options"][a["N4"]["option"] - 1])[None], "random of the 4": np.array(s["options"]),
                "R3 correction -> residual": (plan + vec(a["R3"]))[None], "R2 vector -> residual": vec(a["R2"])[None],
                "R1s bit -> residual x2.5 / x0": (np.array(s["plan_scaled"]) if bit else 0 * plan)[None],
                "R1m bit -> residual +3 cm along the policy mean / x0": (plan + GO_CM * np.array(s["mean_dir"]) if bit else 0 * plan)[None],
                "no motion": 0 * plan[None]}
        mg, ml = G.mean(0), L.mean(0)
        hgo = np.linalg.norm(h - mg) < np.linalg.norm(h - ml)
        for n, X in arms.items():
            err.setdefault(n, []).append(np.linalg.norm(X - h, axis=1).mean())
            xgo = np.linalg.norm(X - mg, axis=1) < np.linalg.norm(X - ml, axis=1)
            near.setdefault(n, []).append((xgo == hgo).mean())
            if hgo and np.linalg.norm(h) >= 1:
                nx = np.linalg.norm(X, axis=1)
                if (nx > .3).any():
                    X2 = X[nx > .3]
                    ang.setdefault(n, []).append(np.median(np.degrees(np.arccos(np.clip(X2 @ h / np.linalg.norm(X2, axis=1) / np.linalg.norm(h), -1, 1)))))
            d = X - D.mean(0)
            mah.setdefault(n, []).append(np.median(np.sqrt(np.einsum("ni,ij,nj->n", d, iC, d))))
    ep = np.array([S[i]["ep"] for i in ids])
    U = np.unique(ep)
    rng = np.random.default_rng(0)

    def paired(a, b):
        d = np.array(err[a]) - np.array(err[b])
        bs = []
        for _ in range(10000):
            idx = np.concatenate([np.flatnonzero(ep == u) for u in rng.choice(U, len(U))])
            bs.append(d[idx].mean())
        bs = np.array(bs)
        return d.mean(), *np.percentile(bs, [2.5, 97.5]), min(1.0, 2 * min((bs >= 0).mean(), (bs <= 0).mean())), float((d < 0).mean())
    hg = np.array([np.linalg.norm(np.array(S[i]["human"]) - np.array(S[i]["D"])[np.array(S[i]["isgo"])].mean(0)) < np.linalg.norm(np.array(S[i]["human"]) - np.array(S[i]["D"])[~np.array(S[i]["isgo"])].mean(0)) for i in ids])
    bits = np.array([A[i]["N1"]["command"] == "go" for i in ids])
    T = ["# go_or_hold A: accuracy of Astra's call by interface (pi0.5-DROID go / hold states)", "",
         f"{len(ids)} states, {len(U)} episodes. Error = distance to the human's displacement over the next 8 steps. The human goes in {hg.mean():.0%}; Astra (N1) says go in {bits.mean():.0%}.", "",
         "| arm | error cm, mean | median | same side as the human (go / hold) | angle to the human when the human goes, deg | Mahalanobis to the policy |", "|---|---:|---:|---:|---:|---:|"]
    for n in err:
        T.append(f"| {n} | {np.mean(err[n]):.2f} | {np.median(err[n]):.2f} | {np.mean(near[n]):.2f} | {np.median(ang[n]) if n in ang else float('nan'):.0f} | {np.median(mah[n]):.1f} |")
    pairs = [("N1 bit -> noise", "R3 correction -> residual", "PRIMARY"), ("N4 pick of 4 -> noise", "R3 correction -> residual", "secondary"),
             ("N1 bit -> noise", "R1m bit -> residual +3 cm along the policy mean / x0", "secondary"), ("N1 bit -> noise", "R1s bit -> residual x2.5 / x0", "extra"),
             ("N1 bit -> noise", "R2 vector -> residual", "extra"), ("N1 bit -> noise", "policy alone", "extra"), ("N4 pick of 4 -> noise", "random of the 4", "extra"),
             ("R3 correction -> residual", "policy alone", "extra")]
    T += ["", "Paired error difference, first minus second (negative = the first is better); interval and p from a bootstrap over episodes.", "",
          "| first | second | role | mean difference cm | 95 % interval | p | first better at |", "|---|---|---|---:|---|---:|---:|"]
    res = {}
    for a, b, role in pairs:
        m, lo, hi, p, w = paired(a, b)
        res[f"{a} vs {b}"] = dict(diff=m, lo=lo, hi=hi, p=p, better=w, role=role)
        T.append(f"| {a} | {b} | {role} | {m:+.2f} | {lo:+.2f} to {hi:+.2f} | {p:.3f} | {w:.0%} |")
    sec = [A[i][f]["seconds"] for i in ids for f in IFACES]
    tok = [A[i][f]["tokens"] or 0 for i in ids for f in IFACES]
    T += ["", f"Astra: {len(sec)} calls, median {np.median(sec):.0f} s, {sum(tok) / 1e6:.1f} M tokens."]
    (out / "summary.md").write_text("\n".join(T) + "\n")
    json.dump(dict(n=len(ids), arms={n: dict(err=np.mean(err[n]), side=np.mean(near[n])) for n in err}, pairs=res), open(out / "summary.json", "w"), indent=1)
    print("\n".join(T))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["build", "ask", "analyze"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    dict(build=lambda: build(a.out), ask=lambda: run(a.out, a.limit, a.workers), analyze=lambda: analyze(a.out))[a.step]()
