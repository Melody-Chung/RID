"""scene_change (GPU + simulator): the noise templates of direction_templates under a changed picture. Launched by scripts/launch.sh (see run.sh).

Per state and condition: base chunk (same noise), 14 edits inverted (FlowDAgger) on the changed picture, 14 template pushes and 14 direct offsets executed for 10 steps.
Then pi0 alone, closed loop, N episodes per condition."""

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from rid.directions import NONE, SEVEN_DOF
from rid.editors import Request, build_editors
from rid.metrics import motion
from rid.noise_transfer import fit_templates
from rid.pi0_libero import Pi0LiberoBackend
from rid.probe import policy_obs, receive, send

ROOT = Path(__file__).resolve().parents[3]
CONDS = ("clean", "light", "camera", "clutter")


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sim-python", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--suite", default="libero_goal")
    p.add_argument("--task-id", type=int, default=0)
    p.add_argument("--source", default=str(ROOT / "runs/noise_action_map/direction_templates/elements/probe/probe.npz"))
    p.add_argument("--alpha", type=float, default=.25)
    p.add_argument("--max-states", type=int, default=50)
    p.add_argument("--states-per-episode", type=int, default=4)
    p.add_argument("--seed-start", type=int, default=13)          # direction_templates made the templates on 0-12
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--max-t", type=int, default=300)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--success-episodes", type=int, default=20)
    return p.parse_args(argv)


class Sim:
    def __init__(self, a, out):
        self.log = open(out / "simulator.log", "w")
        self.proc = subprocess.Popen([a.sim_python, "-u", "-m", "experiments.noise_action_map.scene_change.worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log)
        self.info = self("setup", dict(suite=a.suite, task_id=a.task_id, max_t=a.max_t, out=str(out)))

    def __call__(self, cmd, *args):
        send(self.proc.stdin, (cmd, args))
        ok, r = receive(self.proc.stdout)
        if not ok:
            raise RuntimeError(f"simulator: {r}")
        return r

    def close(self):
        try:
            self("close")
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()


def main(argv=None):
    a = parse_args(argv)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    assert not (out / "scene.npz").exists(), f"{out}/scene.npz exists"
    keys, T, info = fit_templates(a.source)
    tpl = {d: t for (d, al), t in zip(keys, T) if abs(al - a.alpha) < 1e-9}
    dirs = [d for d in SEVEN_DOF if d in tpl]
    assert len(dirs) == 14, dirs
    assert not set(range(a.seed_start, a.seed_start + a.max_states)) & set(info["train_episode_seeds"])
    sim, t0 = Sim(a, out), time.monotonic()
    be = Pi0LiberoBackend(a.checkpoint, a.batch, 10)
    direct, inv = build_editors("direct,inv:flowdagger", "offset", "keep_base")
    reqs = [Request(d, a.alpha) for d in dirs]
    prompt, S, chk, seed = sim.info["language"], [], {}, a.seed_start
    try:
        while len(S) < a.max_states:
            obs = sim("episode", seed)
            rng = np.random.default_rng(seed)
            for k in range(a.states_per_episode):
                if len(S) >= a.max_states:
                    break
                z, z2 = be.sample_noise(rng)[0], be.sample_noise(rng)[0]
                rec = dict(seed=seed, t=k * a.steps, hand=np.asarray(obs["robot0_eef_pos"]))
                base_clean = None
                for c in CONDS:
                    look = sim("look", c)
                    ctx = be.context(policy_obs(look, prompt))
                    internal = be.denoise(ctx, np.stack([z, z2]))
                    base, other = (be.to_env(x, ctx.state) for x in internal)
                    if not chk:
                        be.check_sampler(ctx)
                        chk["determinism"] = float(np.abs(be.denoise(ctx, z[None])[0] - internal[0]).max())
                        chk["look_clean_vs_obs"] = float(np.abs(look["agentview_image"].astype(float) - obs["agentview_image"]).mean())
                    R = inv(be, ctx, z, internal[0], base, reqs + [Request(NONE, 0.)])
                    push = [be.to_env(x, ctx.state) for x in be.denoise(ctx, np.stack([z + tpl[d] for d in dirs]))]
                    dirc = [r["actions"] for r in direct(be, ctx, z, internal[0], base, reqs)]
                    ends = sim("branch", c, [np.asarray(x[:a.steps]) for x in [base, other] + push + dirc])
                    M = [motion(e, ends[0]) for e in ends]
                    rec[c] = dict(dz=np.stack([r["z"][:, :7] - R[-1]["z"][:, :7] for r in R[:-1]]), z_none=R[-1]["z"][:, :7], recon=[r["recon_mse"] for r in R],
                                  end=ends[0]["robot0_eef_pos"], base=base, other=np.linalg.norm(M[1][0]),
                                  tr=np.stack([m[0] for m in M[2:]]), rot=np.stack([m[1] for m in M[2:]]), grip=np.array([m[2] for m in M[2:]]))
                    if c == "clean":
                        base_clean = base
                S.append(rec)
                obs = sim("advance", base_clean[:a.steps])
                print(f"[scene_change] state {len(S)}/{a.max_states} {time.monotonic() - t0:.0f}s seed {seed} shift cm " +
                      " ".join(f"{c} {100 * np.linalg.norm(rec[c]['end'] - rec['clean']['end']):.2f}" for c in CONDS[1:]) + f" other noise {100 * rec['clean']['other']:.2f} {chk}", flush=True)
            seed += 1
        arr = {f"{c}_{k}": np.stack([np.asarray(s[c][k]) for s in S]).astype(np.float32) for c in CONDS for k in S[0]["clean"]}
        np.savez_compressed(out / "scene.npz", dirs=dirs, templates=np.stack([tpl[d][:, :7] for d in dirs]), seed=[s["seed"] for s in S], t=[s["t"] for s in S], checks=json.dumps(chk),
                            args=json.dumps(vars(a)), **arr)
        print(f"[scene_change] STATES DONE {time.monotonic() - t0:.0f}s", flush=True)
        for e in range(a.success_episodes):                       # pi0 alone, inside each condition; episode-major, so conditions stay paired
            for c in CONDS:
                s = a.seed_start + e
                sim("episode", s)
                obs, rng, t, ok = sim("start_roll", c), np.random.default_rng(10_000 + s), 0, False
                while t < a.max_t and not ok:
                    ctx = be.context(policy_obs(obs, prompt))
                    act = be.to_env(be.denoise(ctx, be.sample_noise(rng))[0], ctx.state)[:a.steps]
                    obs, ok = sim("roll", act)
                    t += a.steps
                sim("end_roll")
                with open(out / "success.jsonl", "a") as f:
                    f.write(json.dumps(dict(seed=s, cond=c, success=bool(ok), t=t)) + "\n")
                print(f"[scene_change] success ep {e + 1}/{a.success_episodes} {c} {ok} t={t} {time.monotonic() - t0:.0f}s", flush=True)
        print(f"[scene_change] ALL DONE {time.monotonic() - t0:.0f}s", flush=True)
    finally:
        sim.close()


if __name__ == "__main__":
    main()
