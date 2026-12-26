"""Extra pi0 flow samplers for prompt_steering C (training-free; same weights, same Euler grid as the backend).

Convention (OpenPI pi0): x_t = t * noise + (1 - t) * action, v = noise - action, sampling t: 1 -> 0,
x_{t-h} = x_t - h * v(x_t, t).  From one velocity evaluation:
    a_hat = x_t - t * v        (predicted clean action)
    n_hat = x_t + (1 - t) * v  (predicted noise)

guided   at every step with t > t_stop, pull a_hat toward a target: a_hat += W * (target - a_hat),
         then x_{t-h} = (t-h) * n_hat + (1-t+h) * a_hat. W = 0 reproduces plain Euler exactly.
         Steering inside the flow: pi0 keeps integrating its own field from its own noise.
sdedit   x_{t0} = t0 * noise + (1 - t0) * target, then plain Euler from t0 to 0 (project onto pi0's manifold).
cfg      v = v(x, t | c1) + w * (v(x, t | c2) - v(x, t | c1))   (prompt guidance between two conditions)
"""

import functools


def build_extra(model, num_steps=10):
    import jax
    import jax.numpy as jnp
    from flax import nnx
    from openpi.models import model as model_mod
    from openpi.models.pi0 import make_attn_mask

    graph, _ = nnx.split(model)
    dt = 1.0 / num_steps

    def velocity_fn(policy, observation):
        observation = model_mod.preprocess_observation(None, observation, train=False)
        prefix, mask, ar = policy.embed_prefix(observation)
        _, cache = policy.PaliGemma.llm([prefix, None], mask=make_attn_mask(mask, ar),
                                        positions=jnp.cumsum(mask, axis=1) - 1)

        def velocity(x, t):
            suffix = policy.embed_suffix(observation, x, jnp.full((x.shape[0],), t))
            tokens, valid, ar2 = suffix[:3]
            attn = jnp.concatenate([
                jnp.broadcast_to(mask[:, None, :], (x.shape[0], tokens.shape[1], mask.shape[1])),
                make_attn_mask(valid, ar2)], axis=-1)
            kwargs = {"adarms_cond": [None, suffix[3]]} if len(suffix) == 4 else {}
            (_, out), _ = policy.PaliGemma.llm([None, tokens], mask=attn, kv_cache=cache,
                                               positions=mask.sum(-1)[:, None] + jnp.cumsum(valid, axis=-1) - 1,
                                               **kwargs)
            return policy.action_out_proj(out[:, -policy.action_horizon:])
        return velocity

    @jax.jit
    def guided(state, observation, x, target, weight, t_stop):
        vel = velocity_fn(nnx.merge(graph, state), observation)

        def step(i, x):
            t = 1.0 - i * dt
            v = vel(x, t)
            a_hat, n_hat = x - t * v, x + (1.0 - t) * v
            g = (t > t_stop).astype(x.dtype)
            a_hat = a_hat + g * weight * (target - a_hat)
            return (t - dt) * n_hat + (1.0 - t + dt) * a_hat
        return jax.lax.fori_loop(0, num_steps, step, x)

    @functools.partial(jax.jit, static_argnums=(4,))
    def sdedit(state, observation, noise, target, k):
        vel = velocity_fn(nnx.merge(graph, state), observation)
        t0 = k * dt
        x = t0 * noise + (1.0 - t0) * target
        return jax.lax.fori_loop(num_steps - k, num_steps, lambda i, x: x - dt * vel(x, 1.0 - i * dt), x)

    @jax.jit
    def cfg(state, obs1, obs2, x, w):
        policy = nnx.merge(graph, state)
        v1, v2 = velocity_fn(policy, obs1), velocity_fn(policy, obs2)

        def step(i, x):
            t = 1.0 - i * dt
            a = v1(x, t)
            return x - dt * (a + w * (v2(x, t) - a))
        return jax.lax.fori_loop(0, num_steps, step, x)

    return dict(guided=guided, sdedit=sdedit, cfg=cfg)
