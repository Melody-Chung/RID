"""mode_commitment GPU engine: OpenPI flow sampler with the prefix KV cache computed once per observation, the full
trajectory x_0..x_K, and integration from an arbitrary step k (for pushes / perturbations at x_k).

Convention (matches OpenPI pi0.py sample_actions): t runs 1 -> 0, x_{k+1} = x_k - dt * v(x_k, t_k), t_k = 1 - k*dt.
"""

import dataclasses

import numpy as np


class Engine:
    def __init__(self, config, checkpoint, batch=64, K=10):
        import jax
        import jax.numpy as jnp
        from flax import nnx
        from openpi.models import model as _model
        from openpi.models.pi0 import make_attn_mask
        from openpi.policies import policy_config
        from openpi.training import config as _config

        self.jax, self.jnp, self._model = jax, jnp, _model
        cfg = _config.get_config(config)
        self.policy = policy_config.create_trained_policy(cfg, str(checkpoint))
        model = self.policy._model
        self.model = model
        self.H, self.D = model.action_horizon, model.action_dim
        self.B, self.K = batch, K
        graph, state = nnx.split(model)
        self.state = state
        dt = 1.0 / K

        def prefix(state, obs):
            m = nnx.merge(graph, state)
            obs = _model.preprocess_observation(None, obs, train=False)
            tok, mask, ar = m.embed_prefix(obs)
            _, cache = m.PaliGemma.llm([tok, None], mask=make_attn_mask(mask, ar), positions=jnp.cumsum(mask, axis=1) - 1)
            return cache, mask, obs

        def velocity_fn(m, cache, mask, st, x, t):
            B = x.shape[0]
            cache = jax.tree.map(lambda c: jnp.broadcast_to(c, (c.shape[0], B) + c.shape[2:]), cache)
            mask = jnp.broadcast_to(mask, (B, mask.shape[1]))
            obs = jax.tree.map(lambda v: jnp.broadcast_to(v, (B,) + v.shape[1:]), st)
            tokens, valid, ar, adarms = m.embed_suffix(obs, x, jnp.full((B,), t))
            attn = jnp.concatenate([jnp.broadcast_to(mask[:, None, :], (B, tokens.shape[1], mask.shape[1])),
                                    make_attn_mask(valid, ar)], axis=-1)
            (_, out), _ = m.PaliGemma.llm([None, tokens], mask=attn, kv_cache=cache,
                                          positions=mask.sum(-1)[:, None] + jnp.cumsum(valid, axis=-1) - 1,
                                          adarms_cond=[None, adarms])
            return m.action_out_proj(out[:, -m.action_horizon:])

        def traj(state, cache, mask, st, z):
            m = nnx.merge(graph, state)

            def step(x, i):
                xn = x - dt * velocity_fn(m, cache, mask, st, x, 1.0 - i * dt)
                return xn, xn
            _, xs = jax.lax.scan(step, z, jnp.arange(K))
            return jnp.concatenate([z[None], xs], 0)

        def from_k(state, cache, mask, st, x, k):
            m = nnx.merge(graph, state)
            return jax.lax.fori_loop(k, K, lambda i, x: x - dt * velocity_fn(m, cache, mask, st, x, 1.0 - i * dt), x)

        self._prefix = jax.jit(prefix)
        self._traj = jax.jit(traj)
        self._from_k = jax.jit(from_k)

    # -------------------------------------------------------------- public
    def set_obs(self, obs_dict):
        jax, jnp = self.jax, self.jnp
        self.inp = self.policy._input_transform(jax.tree.map(lambda x: x, obs_dict))
        batch = jax.tree.map(lambda x: jnp.asarray(x)[None], self.inp)
        self.obs1 = self._model.Observation.from_dict(batch)
        self.cache, self.mask, self.st = self._prefix(self.state, self.obs1)

    def _batches(self, X, fn):
        out = []
        B = self.B
        for s in range(0, len(X), B):
            x = X[s:s + B]
            n = len(x)
            if n < B:
                x = np.concatenate([x, np.repeat(x[-1:], B - n, 0)])
            y = np.asarray(fn(self.jnp.asarray(x, self.jnp.float32)), np.float32)
            out.append(y[:, :n] if y.ndim == 4 else y[:n])
        return np.concatenate(out, axis=1 if out[0].ndim == 4 else 0)

    def trajectories(self, Z):
        """Z (n, H, D) -> xs (K+1, n, H, D) float32."""
        return self._batches(Z, lambda z: self._traj(self.state, self.cache, self.mask, self.st, z))

    def integrate(self, X, k):
        """X (n, H, D) taken as x_k -> x_K (n, H, D)."""
        kk = self.jnp.asarray(k, self.jnp.int32)
        return self._batches(X, lambda x: self._from_k(self.state, self.cache, self.mask, self.st, x, kk))

    def to_env(self, A):
        """Internal actions (n, rows, D) -> env actions (n, rows, used dims)."""
        st = np.asarray(self.inp["state"])
        n, r = A.shape[:2]
        flat = np.asarray(self.policy._output_transform({"state": st, "actions": np.asarray(A).reshape(n * r, -1)})["actions"])
        return flat.reshape(n, r, -1)

    def reference_sample(self, z):
        """OpenPI's own sampler (batch 1) for the bit-exactness check."""
        jax = self.jax
        out = self.model.sample_actions(jax.random.key(0), self.obs1, noise=self.jnp.asarray(z[None], self.jnp.float32),
                                        num_steps=self.K)
        return np.asarray(out[0] if isinstance(out, tuple) else out, np.float32)[0]


@dataclasses.dataclass
class SimpleObs:
    state: object
