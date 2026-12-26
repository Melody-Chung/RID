"""retarget_rl step 1: DSRL with a shifted centre on pi0-LIBERO (see DESIGN.md, "Step 1").

z = z0 + z_c(o, g) + b * P(a): a = SAC actor output in [-1, 1]^7, P broadcasts it to every chunk row (noise dims 0-6).
z_c = 0 when the controller's wish fits in the actor's own range (plain DSRL), else the mapper push (OOD centre).
FRS arms (frs_dsrl, frs_center): same gate, same actor features,
but the OOD centre is FRS instead of the mapper: the reference chunk = pi0's chunk + u on x/y (what residual_rl executes
before its actor), inverted with 10-step reverse Euler, padding dims 7+ from z0; z = z_FRS + b * P(a).

    launch experiments.mapper_vs_frs.retarget_rl.dsrl --out runs/mapper_vs_frs/retarget_rl/dsrl --arms shift_dsrl,dsrl,residual_rl
    launch experiments.mapper_vs_frs.retarget_rl.dsrl --out runs/mapper_vs_frs/retarget_rl/dsrl_frs --arms frs_dsrl --eval-arms frs_center
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from rid.pi0_libero import Pi0LiberoBackend
from rid.mapper import NoiseMapper, Segment, calibrate
from rid.sim_pool import Decoder, Pool
from experiments.mapper_vs_frs.frs_vs_residual.run_steering import Batch

TRAINED = ("shift_dsrl", "dsrl", "residual_rl", "frs_dsrl")
EVAL_ONLY = ("pi0", "center_only", "frs_center")
FRS_ARMS = ("frs_dsrl", "frs_center")
NOISE_ARMS = ("dsrl", "shift_dsrl", "center_only") + FRS_ARMS
SEG, LIFT_CM, POST_STEPS = 8, 3.0, 64
ACT_DIM, OBS_DIM = 7, 15


def bodies_cm(scene):
    return {k: np.asarray(v, np.float64) * 100 for k, v in scene["bodies"].items()}


def typ(z, dims=7):
    return float((np.asarray(z)[..., :dims] ** 2).mean())


# ----------------------------------------------------------------------------------------------- SAC (torch, CPU)
class SAC:
    def __init__(self, obs_dim, act_dim, args, seed):
        import torch
        import torch.nn as nn
        torch.manual_seed(seed)
        torch.set_num_threads(4)
        self.t, self.nn = torch, nn
        h = args.hidden

        def mlp(i, o):
            return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))
        self.actor = mlp(obs_dim, 2 * act_dim)
        self.q1, self.q2 = mlp(obs_dim + act_dim, 1), mlp(obs_dim + act_dim, 1)
        self.q1t, self.q2t = mlp(obs_dim + act_dim, 1), mlp(obs_dim + act_dim, 1)
        self.q1t.load_state_dict(self.q1.state_dict())
        self.q2t.load_state_dict(self.q2.state_dict())
        self.log_alpha = torch.zeros(1, requires_grad=True)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=args.lr)
        self.opt_q = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=args.lr)
        self.opt_al = torch.optim.Adam([self.log_alpha], lr=args.lr)
        self.gamma, self.tau, self.target_ent, self.act_dim = args.gamma, 0.005, -float(act_dim), act_dim

    def _pi(self, o):
        t = self.t
        mu, ls = self.actor(o).chunk(2, -1)
        ls = ls.clamp(-5, 2)
        eps = t.randn_like(mu)
        pre = mu + ls.exp() * eps
        a = t.tanh(pre)
        logp = (-0.5 * eps ** 2 - ls - 0.5 * np.log(2 * np.pi)).sum(-1) - t.log(1 - a ** 2 + 1e-6).sum(-1)
        return a, logp, t.tanh(mu)

    def act(self, obs, deterministic=False):
        with self.t.no_grad():
            a, _, m = self._pi(self.t.as_tensor(obs, dtype=self.t.float32))
        return (m if deterministic else a).numpy()

    def update(self, batch):
        t = self.t
        o, a, r, o2, d = (t.as_tensor(x, dtype=t.float32) for x in batch)
        alpha = self.log_alpha.exp().detach()
        with t.no_grad():
            a2, lp2, _ = self._pi(o2)
            x2 = t.cat([o2, a2], -1)
            qt = t.min(self.q1t(x2), self.q2t(x2)).squeeze(-1) - alpha * lp2
            y = r + self.gamma * (1 - d) * qt
        x = t.cat([o, a], -1)
        lq = ((self.q1(x).squeeze(-1) - y) ** 2).mean() + ((self.q2(x).squeeze(-1) - y) ** 2).mean()
        self.opt_q.zero_grad()
        lq.backward()
        self.opt_q.step()
        an, lp, _ = self._pi(o)
        xn = t.cat([o, an], -1)
        la = (alpha * lp - t.min(self.q1(xn), self.q2(xn)).squeeze(-1)).mean()
        self.opt_a.zero_grad()
        la.backward()
        self.opt_a.step()
        lal = -(self.log_alpha * (lp.detach() + self.target_ent)).mean()
        self.opt_al.zero_grad()
        lal.backward()
        self.opt_al.step()
        with t.no_grad():
            for net, tgt in ((self.q1, self.q1t), (self.q2, self.q2t)):
                for p, pt in zip(net.parameters(), tgt.parameters()):
                    pt.mul_(1 - self.tau).add_(self.tau * p)
        return dict(q=float(lq), pi=float(la), alpha=float(alpha))

    def state(self):
        return {k: getattr(self, k).state_dict() for k in ("actor", "q1", "q2", "q1t", "q2t")} | \
               dict(log_alpha=self.log_alpha.detach().clone())


class Replay:
    def __init__(self, n, od, ad):
        self.o, self.a = np.zeros((n, od), np.float32), np.zeros((n, ad), np.float32)
        self.r, self.o2, self.d = np.zeros(n, np.float32), np.zeros((n, od), np.float32), np.zeros(n, np.float32)
        self.n, self.i, self.full = n, 0, False

    def add(self, o, a, r, o2, d):
        self.o[self.i], self.a[self.i], self.r[self.i], self.o2[self.i], self.d[self.i] = o, a, r, o2, d
        self.i = (self.i + 1) % self.n
        self.full = self.full or self.i == 0

    def __len__(self):
        return self.n if self.full else self.i

    def sample(self, k, rng):
        j = rng.integers(0, len(self), k)
        return self.o[j], self.a[j], self.r[j], self.o2[j], self.d[j]


# ----------------------------------------------------------------------------------------------- environment
class Slot:
    """One simulator worker's current episode."""

    def __init__(self):
        self.active = False


class Runner:
    def __init__(self, pool, dec, backend, mapper, args):
        self.pool, self.dec, self.b, self.m, self.args = pool, dec, backend, mapper, args
        self.W = len(pool.sims)
        self.ups = {ax: (mapper.calib["axes"]["+" + ax]["unit_per_step"], mapper.calib["axes"]["-" + ax]["unit_per_step"])
                    for ax in ("x", "y")}
        self.n_done, self.t0, self.last_eval = 0, time.monotonic(), None

    def progress(self, k):
        """Progress line: '[TAG-P] name episodes_done target seconds'."""
        a_ = self.args
        before, self.n_done = self.n_done, self.n_done + k
        if a_.status_tag and (self.n_done // 10 > before // 10):
            print(f"[{a_.status_tag}-P] {a_.name} {self.n_done} {a_.status_target} {int(time.monotonic() - self.t0)}",
                  flush=True)

    # -- controller (step 0) and centre
    def pred_xy(self, act):
        m = self.m.predicted_motion(act)
        return np.array([m["x"], m["y"]])

    def wish(self, s, base):
        e = s.g - s.hand[:2] - self.pred_xy(base[:SEG])
        u = np.zeros(2)
        for i, ax in enumerate(("x", "y")):
            ups = self.ups[ax][0] if e[i] >= 0 else self.ups[ax][1]
            u[i] = e[i] / (SEG * ups)
        return np.clip(u, -self.args.u_max, self.args.u_max)

    def centre(self, u):
        u6 = np.zeros(6)
        u6[:2] = u
        dz = np.clip(self.m.delta(Segment("c", SEG, {}, None), u6), -self.args.max_push, self.args.max_push)
        ood = float(np.abs(dz).max()) > self.args.b
        return (dz if ood else np.zeros_like(dz)), ood

    def feats(self, s):
        sc = s.scene
        obj = sc[s.named][:2] if s.named in sc else s.g
        f = np.concatenate([s.hand / 20.0, [s.grip * 10.0], (s.g - s.hand[:2]) / 10.0, (obj - s.hand[:2]) / 10.0,
                            [np.linalg.norm(s.g - s.hand[:2]) / 10.0, s.k / 30.0], s.pred / 10.0, s.czc / 8.0,
                            [float(s.ood)]])
        return f.astype(np.float32)

    # -- episodes
    def reset(self, slots, idx, jobs):
        """jobs: list of (seed, target_index, rng_seed) for the slots in idx."""
        res = self.pool.call("episode", [(jobs[idx.index(w)][0],) if w in idx else None for w in range(self.W)])
        sc = self.pool.call("scene", [() if w in idx else None for w in range(self.W)])
        for w in idx:
            seed, ti, rs = jobs[idx.index(w)]
            s = slots[w]
            s.active, s.seed, s.ti, s.obs = True, seed, ti, res[w]
            s.b0 = bodies_cm(sc[w])
            interest = list(sc[w]["objects_of_interest"])
            others = sorted(k for k in s.b0 if k not in interest)
            others = [k for k in others if not any(x in k for x in ("basket", "tray", "plate", "bowl"))]
            s.named = others[ti % len(others)]
            s.g = s.b0[s.named][:2].copy()
            s.rng = np.random.default_rng(rs)
            s.phase, s.k, s.post, s.t = "steer", 0, 0, 0
            s.pending, s.prev, s.ret, s.close, s.lifted = None, None, 0.0, None, None
            s.typs, s.oods, s.scene = [], [], s.b0
            s.pred, s.czc, s.ood = np.zeros(2), np.zeros(2), False
            self._read(s)

    def _read(self, s):
        s.hand = np.asarray(s.obs["robot0_eef_pos"], np.float64) * 100
        q = np.asarray(s.obs["robot0_gripper_qpos"], np.float64)
        s.grip = float(q[0] - q[1]) if q.size >= 2 else float(q[0])
        s.d = float(np.linalg.norm(s.g - s.hand[:2]))

    def step(self, slots, arm, actor, agent, deterministic, zero_actor=False):
        """One chunk for every active slot. Returns finished episode records and completed transitions."""
        a_ = self.args
        W = self.W
        act_ids = [w for w in range(W) if slots[w].active]
        steer = [w for w in act_ids if slots[w].phase == "steer"]
        Z0 = {w: self.b.sample_noise(slots[w].rng, 1)[0] for w in act_ids}
        need_base = arm in ("shift_dsrl", "center_only", "residual_rl") + FRS_ARMS
        base, bt, X0 = {}, None, None
        if need_base and steer:
            if arm in FRS_ARMS:                             # same decode as Decoder, but keeps the internal chunk
                bt = Batch(self.b, [slots[w].obs for w in steer], self.dec.language)
                X0 = bt.run("denoise", np.stack([Z0[w] for w in steer]))
                A = bt.env(X0)
            else:
                A = self.dec([slots[w].obs for w in steer], [Z0[w] for w in steer])
            base = {w: A[i] for i, w in enumerate(steer)}
        # actor
        acts, trans = {}, []
        if steer:
            for w in steer:
                s = slots[w]
                if need_base:
                    s.pred = self.pred_xy(base[w][:SEG])
                    u = self.wish(s, base[w])
                    s.u = u
                    if arm in ("shift_dsrl", "center_only"):
                        s.zc, s.ood = self.centre(u)
                        s.czc = s.zc[0, :2].copy()
                    elif arm in FRS_ARMS:                   # same gate and features as shift_dsrl; centre set below
                        dz, s.ood = self.centre(u)
                        s.zc, s.czc = None, dz[0, :2].copy()
                    else:
                        s.zc, s.ood, s.czc = None, False, u.copy()
                else:
                    s.zc, s.ood, s.czc, s.u = None, False, np.zeros(2), np.zeros(2)
                s.f = self.feats(s)
                if s.prev is not None:                     # complete last chunk's transition with this state
                    trans.append((*s.prev, s.f, 0.0))
                    s.prev = None
            F = np.stack([slots[w].f for w in steer])
            if arm in EVAL_ONLY or zero_actor:
                Aact = np.zeros((len(steer), ACT_DIM), np.float32)
            elif actor == "random":
                Aact = np.random.default_rng().uniform(-1, 1, (len(steer), ACT_DIM)).astype(np.float32)
            else:
                Aact = agent.act(F, deterministic)
            acts = {w: Aact[i] for i, w in enumerate(steer)}
            if arm in FRS_ARMS and any(slots[w].ood for w in steer):
                R = np.stack([base[w] for w in steer]).copy()
                R[:, :, :2] += np.stack([slots[w].u for w in steer])[:, None]
                ZR = bt.run("euler_reverse", bt.internal(np.clip(R, -1, 1), X0))
                for i, w in enumerate(steer):
                    if slots[w].ood:
                        ZR[i, :, ACT_DIM:] = Z0[w][:, ACT_DIM:]      # padding dims: fresh N(0, I) (FRS App. C)
                        slots[w].zc = ZR[i] - Z0[w]
        # build noises / actions
        Zf, chunks = {}, {}
        for w in act_ids:
            s = slots[w]
            if s.phase != "steer" or arm == "pi0":
                Zf[w] = Z0[w]
            elif arm in NOISE_ARMS:
                z = Z0[w].copy()
                if s.zc is not None:
                    z = z + s.zc
                z[:, :ACT_DIM] += a_.b * acts[w][None]
                Zf[w] = z
            else:                                           # residual_rl
                c = base[w].copy()
                c[:, :2] += s.u[None]
                c[:, :ACT_DIM] += a_.b_res * acts[w][None]
                chunks[w] = np.clip(c, -1, 1)
        todo = [w for w in act_ids if w not in chunks]
        if todo:
            A = self.dec([slots[w].obs for w in todo], [Zf[w] for w in todo])
            for i, w in enumerate(todo):
                chunks[w] = A[i]
        # execute (cut the steering chunk at pi0's first close)
        per = [None] * W
        for w in act_ids:
            s = slots[w]
            c = chunks[w]
            n = SEG
            if s.phase == "steer":
                cl = np.flatnonzero(c[:SEG, 6] > 0)
                if cl.size:
                    n = int(cl[0]) + 1
                s.typs.append(typ(Zf.get(w, Z0[w])))
                s.oods.append(bool(s.ood))
            s.n = n
            per[w] = (c[:n], False)
        res = self.pool.call("execute_traj", per)
        scs = self.pool.call("scene", [() if p is not None else None for p in per])
        done_eps = []
        for w in act_ids:
            s = slots[w]
            s.obs = res[w][0]
            rows = res[w][2]
            s.t += s.n
            s.scene = bodies_cm(scs[w])
            d_before = s.d
            self._read(s)
            up = [k for k in s.scene if k in s.b0 and s.scene[k][2] - s.b0[k][2] > LIFT_CM]
            if up and s.lifted is None:
                s.lifted = max(up, key=lambda k: s.scene[k][2] - s.b0[k][2])
            if s.phase == "steer":
                s.k += 1
                r = (d_before - s.d) / 10.0
                closed = chunks[w][s.n - 1, 6] > 0
                if closed:
                    s.close = dict(t=s.t, xy=(rows[s.n - 1, :2] * 100).round(2).tolist(),
                                   err=float(np.linalg.norm(rows[s.n - 1, :2] * 100 - s.g)))
                end_steer = closed or s.k >= a_.max_chunks
                s.ret += r
                if end_steer:
                    s.pending = [s.f, acts[w], r]
                    s.phase, s.post = "post", 0
                else:
                    s.prev = (s.f, acts[w], r)
            else:
                s.post += s.n
            if s.phase == "post" and (s.lifted is not None or s.post >= POST_STEPS):
                named_lift = s.lifted == s.named
                if s.pending is not None:
                    term = a_.lift_reward if named_lift else 0.0
                    o, a, r = s.pending
                    trans.append((o, a, r + term, o, 1.0))
                    s.ret += term
                done_eps.append(dict(seed=s.seed, target=s.named, named_lift=named_lift, lifted=s.lifted,
                                     close=s.close, steer_chunks=s.k, ret=round(s.ret, 3),
                                     typ=float(np.nanmean(s.typs)) if s.typs else float("nan"),
                                     ood_share=float(np.mean(s.oods)) if s.oods else 0.0, steps=s.t))
                s.active = False
        if done_eps:
            self.progress(len(done_eps))
        return done_eps, trans


# ----------------------------------------------------------------------------------------------- loops
def run_eval(runner, arm, agent, args, log, tag, zero_actor=False):
    slots = [Slot() for _ in range(runner.W)]
    jobs = [(seed, ti, 1000 * seed + 10 * ti) for seed in args.eval_seed_list for ti in range(args.n_targets)]
    out = []
    while jobs or any(s.active for s in slots):
        free = [w for w in range(runner.W) if not slots[w].active]
        if jobs and free:
            take = free[:len(jobs)]
            runner.reset(slots, take, [jobs.pop(0) for _ in take])
        eps, _ = runner.step(slots, arm, "policy", agent, True, zero_actor)
        out += eps
    rate = float(np.mean([e["named_lift"] for e in out]))
    errs = [e["close"]["err"] for e in out if e["close"]]
    rec = dict(arm=arm, tag=tag, n=len(out), named_lift=rate, close_err_median=float(np.median(errs)) if errs else None,
               closes=len(errs), typ=float(np.nanmedian([e["typ"] for e in out])),
               ood_share=float(np.mean([e["ood_share"] for e in out])), ret=float(np.mean([e["ret"] for e in out])),
               episodes=out)
    with open(log, "a") as f:
        f.write(json.dumps(rec) + "\n")
    runner.last_eval = rec
    print(f"[retarget_rl] EVAL {arm} {tag}: named lift {rate:.2f} ({sum(e['named_lift'] for e in out)}/{len(out)}) "
          f"close err {rec['close_err_median']} typ {rec['typ']:.2f} ood {rec['ood_share']:.2f} ret {rec['ret']:.2f}",
          flush=True)
    return rec


def train(runner, arm, args, adir):
    agent = SAC(OBS_DIM, ACT_DIM, args, args.rl_seed)
    buf = Replay(200_000, OBS_DIM, ACT_DIM)
    rng = np.random.default_rng(args.rl_seed)
    slots = [Slot() for _ in range(runner.W)]
    n_eps, n_tr, upd, t0 = 0, 0, 0, time.monotonic()
    started = 0
    recent = []
    next_eval = args.eval_every
    run_eval(runner, arm, agent, args, adir / "eval.jsonl", "ep0")
    while n_eps < args.train_episodes:
        free = [w for w in range(runner.W) if not slots[w].active]
        if free and started < args.train_episodes:
            take = free[:args.train_episodes - started]
            jobs = [(int(rng.choice(args.train_seed_list)), int(rng.integers(args.n_targets)), int(rng.integers(1 << 30)))
                    for _ in take]
            runner.reset(slots, take, jobs)
            started += len(take)
        mode = "random" if n_tr < args.warmup else "policy"
        eps, trans = runner.step(slots, arm, mode, agent, False)
        for tr in trans:
            buf.add(*tr)
        n_tr += len(trans)
        info = {}
        if n_tr >= args.warmup:
            for _ in range(len(trans) * args.utd):
                info = agent.update(buf.sample(args.batch, rng))
                upd += 1
        for e in eps:
            n_eps += 1
            recent.append(e["named_lift"])
            e.update(ep=n_eps, transitions=n_tr, updates=upd, elapsed=round(time.monotonic() - t0, 1), **info)
            with open(adir / "train.jsonl", "a") as f:
                f.write(json.dumps(e) + "\n")
            if n_eps % 20 == 0:
                print(f"[retarget_rl] {arm} ep {n_eps} tr {n_tr} upd {upd} lift(last 40) {np.mean(recent[-40:]):.2f} "
                      f"ood {e['ood_share']:.2f} typ {e['typ']:.2f} {info} {time.monotonic() - t0:.0f}s", flush=True)
        if n_eps >= next_eval:
            import torch
            torch.save(agent.state(), adir / "ckpt.pt")
            run_eval(runner, arm, agent, args, adir / "eval.jsonl", f"ep{n_eps}")
            next_eval += args.eval_every
    import torch
    torch.save(agent.state(), adir / "ckpt.pt")
    return agent


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sim-python", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--probe", default="rid/assets/pi0_libero_mapper.json")
    p.add_argument("--suite", default="libero_90")
    p.add_argument("--task-id", type=int, default=46)
    p.add_argument("--arms", default="shift_dsrl,dsrl,residual_rl")
    p.add_argument("--eval-arms", default="pi0,center_only")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--train-seeds", default="100-129")
    p.add_argument("--eval-seeds", default="140-149")
    p.add_argument("--n-targets", type=int, default=3)
    p.add_argument("--train-episodes", type=int, default=800)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--warmup", type=int, default=400)
    p.add_argument("--utd", type=int, default=1)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.97)
    p.add_argument("--b", type=float, default=1.0, help="actor's noise range per element")
    p.add_argument("--b-res", type=float, default=0.3, help="residual_rl actor range, action units")
    p.add_argument("--u-max", type=float, default=1.0)
    p.add_argument("--max-push", type=float, default=8.0)
    p.add_argument("--max-chunks", type=int, default=30)
    p.add_argument("--lift-reward", type=float, default=10.0)
    p.add_argument("--rl-seed", type=int, default=0)
    p.add_argument("--max-t", type=int, default=320)
    p.add_argument("--num-steps", type=int, default=10)
    p.add_argument("--check-zero", action="store_true", help="sanity: dsrl with a zero actor must equal pi0")
    p.add_argument("--name", default="", help="run name in the progress lines")
    p.add_argument("--status-tag", default="", help="print '[TAG-P]' / '[TAG-C]' lines")
    a = p.parse_args(sys.argv[1:] if argv is None else argv)

    def rng_list(x):
        lo, _, hi = x.partition("-")
        return list(range(int(lo), int(hi or lo) + 1))
    a.train_seed_list, a.eval_seed_list = rng_list(a.train_seeds), rng_list(a.eval_seeds)
    a.arm_list = [x for x in a.arms.split(",") if x]
    a.eval_arm_list = [x for x in a.eval_arms.split(",") if x]
    bad = [x for x in a.arm_list if x not in TRAINED] + [x for x in a.eval_arm_list if x not in EVAL_ONLY]
    if bad:
        p.error(f"bad arms {bad}")
    a.seed = a.train_seed_list[0]
    n_ev = len(a.eval_seed_list) * a.n_targets
    a.status_target = n_ev * len(a.eval_arm_list) + len(a.arm_list) * (a.train_episodes + n_ev * (
        a.train_episodes // a.eval_every + 1))
    return a


def frs_sanity(backend, lang, obs, mapper, n=8, u_size=0.5):
    """FRS on this backend: round trip of pi0's own chunk, and how much of an asked x/y offset FRS and the mapper deliver
    over the first SEG rows (pi0's own chunk inverted keeps ~0.66 of the displacement, flow_inversion / frs_vs_residual)."""
    bt = Batch(backend, [obs] * n, lang)
    Z = backend.sample_noise(np.random.default_rng(7), n)
    X0 = bt.run("denoise", Z)
    A0 = bt.env(X0)
    ZR = bt.run("euler_reverse", bt.internal(A0, X0))
    ZR[:, :, ACT_DIM:] = Z[:, :, ACT_DIM:]
    AR = bt.env(bt.run("denoise", ZR))
    U = np.zeros((n, 2))
    U[: n // 2, 0], U[n // 2:, 1] = u_size, u_size
    R = A0.copy()
    R[:, :, :2] += U[:, None]
    ZF = bt.run("euler_reverse", bt.internal(np.clip(R, -1, 1), X0))
    ZF[:, :, ACT_DIM:] = Z[:, :, ACT_DIM:]
    AF = bt.env(bt.run("denoise", ZF))
    ZM = Z.copy()
    for i in range(n):
        u6 = np.zeros(6)
        u6[:2] = U[i]
        ZM[i] = Z[i] + mapper.delta(Segment("c", SEG, {}, None), u6)
    AM = bt.env(bt.run("denoise", ZM))

    def got(A):
        return float(np.median([(A[i] - A0[i])[:SEG, :2].mean(0) @ U[i] / (U[i] @ U[i]) for i in range(n)]))
    spread = np.median([np.abs(A0[i] - A0[(i + 1) % n])[:SEG, :6].mean() for i in range(n)])
    return dict(frs_own_chunk_recon_abs=float(np.median(np.abs(AR - A0)[:, :SEG, :6].mean((1, 2)))),
                frs_noise_to_noise_abs=float(spread),
                frs_own_chunk_inverted_typ=float(np.median([typ(z) for z in ZR])),
                frs_offset_kept=got(AF), mapper_offset_kept=got(AM),
                frs_offset_typ=float(np.median([typ(z) for z in ZF])), mapper_offset_typ=float(np.median([typ(z) for z in ZM])))


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise SystemExit(f"{out}/summary.json exists; use a new --out")
    (out / "args.json").write_text(json.dumps({k: v for k, v in vars(args).items()}, indent=1, default=str))
    backend = Pi0LiberoBackend(args.checkpoint, args.workers, args.num_steps)
    mapper = NoiseMapper(calibrate(args.probe), backend.H, backend.internal_dim)
    pool = Pool(args, out, args.workers)
    try:
        lang = pool.info["language"]
        dec = Decoder(backend, lang)
        runner = Runner(pool, dec, backend, mapper, args)
        obs = pool.all("episode", args.seed)
        z = backend.sample_noise(np.random.default_rng(0), 1)
        a1, a2 = dec([obs[0]], z), dec([obs[0]], z)
        check = dict(determinism=float(np.max(np.abs(a1 - a2))))
        print(f"[retarget_rl] task {args.task_id} '{lang}'; same noise twice {check['determinism']:.3g}", flush=True)
        if args.check_zero:
            r0 = run_eval(runner, "pi0", None, args, out / "check_pi0.jsonl", "check")
            r1 = run_eval(runner, "dsrl", SAC(OBS_DIM, ACT_DIM, args, 0), args, out / "check_zero.jsonl", "check",
                          zero_actor=True)
            same = [(e0["close"], e0["lifted"]) == (e1["close"], e1["lifted"])
                    for e0, e1 in zip(r0["episodes"], r1["episodes"])]
            check["zero_actor_equals_pi0"] = float(np.mean(same))
            print(f"[retarget_rl] sanity: dsrl with zero actor == pi0 in {np.mean(same):.2f} of episodes", flush=True)
        if any(x in FRS_ARMS for x in args.arm_list + args.eval_arm_list):
            check.update(frs_sanity(backend, lang, obs[0], mapper))
            print("[retarget_rl] FRS sanity " + json.dumps({k: round(v, 3) for k, v in check.items()}), flush=True)
        (out / "sanity.json").write_text(json.dumps(check))
        for arm in args.eval_arm_list:
            adir = out / arm
            adir.mkdir(exist_ok=True)
            if not (adir / "eval.jsonl").exists():
                run_eval(runner, arm, None, args, adir / "eval.jsonl", "final")
        for arm in args.arm_list:
            adir = out / arm
            adir.mkdir(exist_ok=True)
            if (adir / "ckpt.pt").exists() and (adir / "eval.jsonl").exists() and \
                    any(json.loads(l)["tag"] == f"ep{args.train_episodes}" for l in open(adir / "eval.jsonl")):
                print(f"[retarget_rl] {arm} already trained; skip", flush=True)
                continue
            for f in ("train.jsonl", "eval.jsonl"):
                (adir / f).unlink(missing_ok=True)
            print(f"[retarget_rl] ===== train {arm}", flush=True)
            train(runner, arm, args, adir)
    finally:
        pool.close()
    if args.status_tag:
        r = runner.last_eval or {}
        print(f"[{args.status_tag}-C] " + json.dumps(dict(name=args.name, episodes=runner.n_done,
                                                          seconds=round(time.monotonic() - runner.t0, 1),
                                                          base_success=r.get("named_lift", float("nan")))), flush=True)
    print("===== retarget_rl 1 collect wrote", out, flush=True)


if __name__ == "__main__":
    main()
