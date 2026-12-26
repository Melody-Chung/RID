"""Invertible flow backend for the DROID checkpoints (pi0_droid, pi05_droid), on top of core.pi0_libero.

Same jitted denoise / invert functions as the LIBERO backend; only the observation keys and the action transforms
differ: DROID state = 7 joint positions + gripper position, actions = 7 joint velocities + gripper position (8 dims).
"""

import os
from types import SimpleNamespace

import numpy as np

from rid.backend import Ctx
from rid.pi0_libero import Pi0LiberoBackend

ENV_DIM = 8


def droid_obs(front, wrist, joint, gripper, prompt):
    return {"observation/exterior_image_1_left": front, "observation/wrist_image_left": wrist,
            "observation/joint_position": np.asarray(joint, np.float32),
            "observation/gripper_position": np.asarray(gripper, np.float32).reshape(1), "prompt": str(prompt)}


class DroidBackend(Pi0LiberoBackend):
    env_dim = ENV_DIM

    def __init__(self, config, checkpoint, batch=16, num_steps=10, fp_per_step=5):
        os.environ["PI0_CONFIG"] = config               # read by Pi0LiberoBackend to pick the OpenPI train config
        super().__init__(checkpoint, batch, num_steps, fp_per_step)

    def context(self, obs):
        jax, jnp = self._jax, self._jnp
        inputs = self.agent_dp._input_transform(jax.tree.map(lambda x: x, obs))
        inputs = jax.tree.map(lambda x: jnp.asarray(x)[None], inputs)
        processed = self._model_mod.Observation.from_dict(inputs)
        rep = jax.tree.map(lambda x: jnp.repeat(x, self.batch, axis=0), processed)
        state = np.concatenate([obs["observation/joint_position"], obs["observation/gripper_position"]]).astype(np.float32)
        return Ctx(obs=obs, state=state, payload=SimpleNamespace(pi0_obs=processed, rep=rep))

    def to_internal(self, actions, state):
        """(H, 8) env actions -> (H, 8) normalized internal actions (DroidInputs -> Normalize)."""
        blank = np.zeros((224, 224, 3), np.uint8)
        data = self.action_inputs({"observation/exterior_image_1_left": blank, "observation/wrist_image_left": blank,
                                   "observation/joint_position": np.asarray(state[:7], np.float32),
                                   "observation/gripper_position": np.asarray(state[7:8], np.float32),
                                   "actions": np.array(actions, np.float32, copy=True)})
        return np.asarray(data["actions"], np.float32)[:, :ENV_DIM]

    def check_sampler(self, ctx):
        """Our denoise vs OpenPI's own sampler with the same noise; env round trip on the 8 action dims."""
        import inspect
        from openpi.shared.nnx_utils import module_jit
        jax = self._jax
        key = jax.random.key(0)
        shape = (1, self.H, self.internal_dim)
        z = jax.random.normal(key, shape)
        kwargs = {"noise": z} if "noise" in inspect.signature(self.raw_model.sample_actions).parameters else {}
        sample = module_jit(self.raw_model.sample_actions, static_argnames=("num_steps",))
        ref = sample(key, ctx.payload.pi0_obs, num_steps=self.num_steps, **kwargs)
        ref = ref[0] if isinstance(ref, tuple) else ref
        ours = self.denoise(ctx, np.asarray(z))
        err = float(np.max(np.abs(ours - np.asarray(ref).reshape(shape))))
        a = self.to_env(ours[0], ctx.state)
        back = self.to_internal(a, ctx.state)
        rt = float(np.max(np.abs(back - ours[0, :, :ENV_DIM])))
        print(f"[droid] OpenPI sampler max error={err:.3g}; env round trip max error={rt:.3g}", flush=True)
        if not np.isfinite(err) or err > 0.05:
            raise RuntimeError("Custom denoising disagrees with the OpenPI sampler")
        return err, rt
