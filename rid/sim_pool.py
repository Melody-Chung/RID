"""Shared pieces of the closed-loop runs: W simulator workers driven in parallel, and batched pi0 decoding.

    pool = Pool(args, out, n)              n LIBERO simulator processes (rid.probe.Simulator)
    dec = Decoder(backend, language)       up to backend.batch different (observation, noise) pairs in one pi0 call
"""

import numpy as np

from rid.probe import Simulator, policy_obs, receive, send

SYNC_TOL = 1e-5                        # m, hand position agreement across workers after a commit


def typ(z, dims=7):
    return float((np.asarray(z)[..., :dims] ** 2).mean())


class Pool:
    """W Simulator processes driven in parallel (send to all, then receive from all)."""

    def __init__(self, args, out, n):
        self.sims = []
        for i in range(n):
            d = out / f"w{i}"
            d.mkdir(parents=True, exist_ok=True)
            self.sims.append(Simulator(args, d))
        self.info = self.sims[0].info

    def call(self, command, per_worker):
        """per_worker: list of argument tuples, or None to skip that worker. Returns results (None where skipped)."""
        for s, a in zip(self.sims, per_worker):
            if a is not None:
                send(s.proc.stdin, (command, tuple(a)))
        out = []
        for s, a in zip(self.sims, per_worker):
            if a is None:
                out.append(None)
                continue
            ok, r = receive(s.proc.stdout)
            if not ok:
                raise RuntimeError(f"Simulator failed ({command}):\n{r}")
            out.append(r)
        return out

    def all(self, command, *args):
        return self.call(command, [args] * len(self.sims))

    def close(self):
        for s in self.sims:
            s.close()


class Decoder:
    """Batched pi0 decoding of (observation, noise) pairs; the batch is always backend.batch (one compiled shape)."""

    def __init__(self, backend, language):
        self.b, self.language = backend, language
        jax = backend._jax
        self._tree = jax.tree

    def __call__(self, obs_list, Z):
        b, jnp = self.b, self.b._jnp
        n = len(obs_list)
        assert n == len(Z) and n <= b.batch
        pobs = [policy_obs(o, self.language) for o in obs_list]
        pad = pobs + [pobs[-1]] * (b.batch - n)
        Zp = np.concatenate([np.asarray(Z, np.float32), np.repeat(np.asarray(Z[-1:], np.float32), b.batch - n, 0)])
        procs = [b.agent_dp._input_transform(self._tree.map(lambda x: x, p)) for p in pad]
        inputs = self._tree.map(lambda *xs: jnp.stack([jnp.asarray(x) for x in xs]), *procs)
        rep = b._model_mod.Observation.from_dict(inputs)
        X = np.asarray(b._fns["denoise"](b.inverter._state, rep, jnp.asarray(Zp)), np.float32)[:n]
        return np.stack([b.to_env(X[i], pobs[i]["observation/state"]) for i in range(n)])


def start_episode(pool, seed):
    obs = pool.all("episode", seed)
    err = max(float(np.max(np.abs(o["robot0_eef_pos"] - obs[0]["robot0_eef_pos"]))) for o in obs)
    if err > SYNC_TOL:
        raise RuntimeError(f"workers disagree after reset: {err:.3g} m")
    return obs
