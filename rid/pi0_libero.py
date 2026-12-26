"""Local pi0-LIBERO backend: Euler denoising and three action->noise inversions.

The sampler integrates t: 1 (noise) -> 0 (action) with K Euler steps,
    x_{t-h} = x_t - h * v(x_t, t),  h = 1/K.
Inverting step by step (t: 0 -> 1), each method follows its published recipe:
    euler_reverse  FRS (Flow Reversal Steering, arXiv 2606.13675, Sec. 4.1):
                   explicit reverse Euler, velocity at the known point,
                   x_{t+h} = x_t + h * v(x_t, t).
    perstep_fp     FlowDAgger (public code release, flow_matching_inverter.py): reverse
                   Euler guess, then fp_per_step (default 5) fixed-point
                   refinements of the implicit step x_{t+h} = x_t + h * v(x_{t+h}, t+h).
    fixed_point    UniSteer (arXiv 2605.10821, Sec. 4.1, Prop. 2): the same
                   implicit step solved by fixed-point iteration from the known
                   point, z^0 = x_t, z^{m+1} = x_t + h * v(z^m, t+h), M (default 16)
                   iterations.

Uses the checkpoint's actual input/output transforms, including state-relative
actions. Supports the installed SAFE OpenPI (three suffix outputs) as well as
OpenPI versions with AdaRMS conditioning (four suffix outputs).
"""

from types import SimpleNamespace

import numpy as np

from rid.backend import Ctx, FlowBackend


def build_flow(model, num_steps=10, fp_per_step=5, unisteer_iters=16):
    import jax
    import jax.numpy as jnp
    from flax import nnx
    from openpi.models import model as model_mod
    from openpi.models.pi0 import make_attn_mask

    graph, state = nnx.split(model)

    def build(mode):
        def run(state, observation, x):
            policy = nnx.merge(graph, state)
            observation = model_mod.preprocess_observation(None, observation, train=False)
            prefix, mask, ar = policy.embed_prefix(observation)
            _, cache = policy.PaliGemma.llm(
                [prefix, None], mask=make_attn_mask(mask, ar),
                positions=jnp.cumsum(mask, axis=1) - 1)

            def velocity(x, t):
                suffix = policy.embed_suffix(
                    observation, x, jnp.full((x.shape[0],), t))
                tokens, valid, ar = suffix[:3]
                attn = jnp.concatenate([
                    jnp.broadcast_to(mask[:, None, :], (x.shape[0], tokens.shape[1], mask.shape[1])),
                    make_attn_mask(valid, ar)], axis=-1)
                kwargs = {"adarms_cond": [None, suffix[3]]} if len(suffix) == 4 else {}
                (_, out), _ = policy.PaliGemma.llm(
                    [None, tokens], mask=attn, kv_cache=cache,
                    positions=mask.sum(-1)[:, None] + jnp.cumsum(valid, axis=-1) - 1,
                    **kwargs)
                return policy.action_out_proj(out[:, -policy.action_horizon:])

            dt = 1.0 / num_steps

            def step(i, x):
                if mode == "denoise":
                    return x - dt * velocity(x, 1.0 - i * dt)
                t = i * dt
                # Implicit inverse of one denoising step: z = x + h * v(z, t + h).
                implicit = lambda _, z: x + dt * velocity(z, t + dt)
                if mode == "fixed_point":      # UniSteer: start from the known point
                    return jax.lax.fori_loop(0, unisteer_iters, implicit, x)
                guess = x + dt * velocity(x, t)  # FRS: explicit reverse Euler
                if mode == "perstep_fp":       # FlowDAgger: refine the Euler guess
                    return jax.lax.fori_loop(0, fp_per_step, implicit, guess)
                return guess

            return jax.lax.fori_loop(0, num_steps, step, x)
        return jax.jit(run)

    return state, {name: build(name) for name in ("denoise", "euler_reverse", "perstep_fp", "fixed_point")}


class Pi0LiberoBackend(FlowBackend):
    env_dim = 7

    def __init__(self, checkpoint, batch=1, num_steps=10, fp_per_step=5, unisteer_iters=16):
        import jax
        import jax.numpy as jnp
        from openpi.models import model as model_mod
        from openpi.training import config, checkpoints
        from openpi.policies.policy import Policy
        from openpi import transforms
        from pathlib import Path

        self._jax, self._jnp, self._model_mod = jax, jnp, model_mod
        self.batch = batch
        checkpoint = Path(checkpoint).expanduser().resolve()
        # pi0_libero unless the checkpoint is a pi0.5 one (or PI0_CONFIG names the OpenPI train config).
        import os
        self.config_name = os.environ.get("PI0_CONFIG") or ("pi05_libero" if "pi05" in checkpoint.name else "pi0_libero")
        cfg = config.get_config(self.config_name)
        print(f"[pi0] loading local weights from {checkpoint} ...", flush=True)
        self.raw_model = cfg.model.load(
            model_mod.restore_params(checkpoint / "params", dtype=jnp.bfloat16))
        data = cfg.data.create(cfg.assets_dirs, cfg.model)
        stats = checkpoints.load_norm_stats(checkpoint / "assets", data.asset_id)
        self.normalize = transforms.Normalize(stats, use_quantiles=data.use_quantile_norm)
        self.action_inputs = transforms.compose([*data.data_transforms.inputs, self.normalize])
        self.agent_dp = Policy(
            self.raw_model,
            transforms=[*data.data_transforms.inputs, self.normalize, *data.model_transforms.inputs],
            output_transforms=[*data.model_transforms.outputs,
                               transforms.Unnormalize(stats, use_quantiles=data.use_quantile_norm),
                               *data.data_transforms.outputs])
        self.H = self.raw_model.action_horizon
        self.internal_dim = self.raw_model.action_dim
        state, self._fns = build_flow(self.raw_model, num_steps, fp_per_step, unisteer_iters)
        self.inverter = SimpleNamespace(_state=state)
        self.num_steps = num_steps
        print(f"[pi0] config={self.config_name} checkpoint={checkpoint}, H={self.H}, D={self.internal_dim}, batch={batch}")

    def context(self, obs):
        jax, jnp = self._jax, self._jnp
        inputs = self.agent_dp._input_transform(jax.tree.map(lambda x: x, obs))
        inputs = jax.tree.map(lambda x: jnp.asarray(x)[None], inputs)
        processed = self._model_mod.Observation.from_dict(inputs)
        rep = jax.tree.map(lambda x: jnp.repeat(x, self.batch, axis=0), processed)
        return Ctx(obs=obs, state=obs["observation/state"],
                   payload=SimpleNamespace(pi0_obs=processed, rep=rep))

    def to_internal(self, actions, state):
        # Run the real data transforms: LiberoInputs -> DeltaActions -> Normalize.
        blank = np.zeros((224, 224, 3), np.uint8)
        data = self.action_inputs({"observation/state": np.array(state, copy=True),
                                   "observation/image": blank, "observation/wrist_image": blank,
                                   "actions": np.array(actions, np.float32, copy=True)})
        return np.asarray(data["actions"], np.float32)

    def to_env(self, internal, state):
        from openpi.transforms import pad_to_dim
        # Normalize at the state's own dim (stats are sliced to it), then pad, as OpenPI's input pipeline does
        # (pi0.5 ships 8-dim state stats; pi0's are padded to 32, where both orders give the same first 8 dims).
        normalized = pad_to_dim(self.normalize({"state": np.array(state, np.float32, copy=True)})["state"], self.internal_dim)
        result = self.agent_dp._output_transform(
            {"state": normalized, "actions": np.array(internal, np.float32, copy=True)})
        return np.asarray(result["actions"], np.float32)

    def check_sampler(self, ctx):
        """Match the original sampler, including SAFE's split of its RNG key."""
        import inspect
        from openpi.shared.nnx_utils import module_jit
        jax = self._jax
        key = jax.random.key(0)
        shape = (1, self.H, self.internal_dim)
        print("[pi0] checking original sampler; first JAX compilation may take a few minutes ...", flush=True)
        if "noise" in inspect.signature(self.raw_model.sample_actions).parameters:
            z = jax.random.normal(key, shape)
            sample = module_jit(self.raw_model.sample_actions, static_argnames=("num_steps",))
            ref = sample(key, ctx.payload.pi0_obs, noise=z, num_steps=self.num_steps)
        else:
            z = jax.random.normal(jax.random.split(key, 1)[0], shape)
            sample = module_jit(self.raw_model.sample_actions,
                                static_argnames=("num_steps", "n_action_samples"))
            ref = sample(key, ctx.payload.pi0_obs, num_steps=self.num_steps, n_action_samples=1)
        if isinstance(ref, tuple):
            ref = ref[0]
        ours = self.denoise(ctx, np.asarray(z))
        err = float(np.max(np.abs(ours - np.asarray(ref).reshape(shape))))
        print(f"[pi0] original sampler max error={err:.3g}")
        if not np.isfinite(err) or err > 0.05:
            raise RuntimeError("Custom denoising disagrees with the original pi0 sampler")
        a = self.to_env(ours[0], ctx.state)
        back = self.to_internal(a, ctx.state)
        np.testing.assert_allclose(back[:, :7], ours[0, :, :7], atol=1e-4, rtol=1e-4)
