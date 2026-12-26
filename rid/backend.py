"""Shared interface for flow-matching policy backends.

    ctx = backend.context(obs)                 # per-observation cache
    X   = backend.denoise(ctx, Z)              # (B,H,D) noise -> internal actions
    Z   = backend.invert(ctx, X, method)       # (B,H,D) internal actions -> noise
    A   = backend.to_env(X[i], state)          # (H,D) -> (H,env_dim) env actions
    X   = backend.to_internal(A, state)        # (H,env_dim) -> (H,D)

Subclasses set ``H``, ``internal_dim``, ``batch``, ``self._fns`` (jitted
``fn(state, observation, x)`` per mode) and ``self.inverter._state``.

Inversion methods (see pi0_libero.py for the exact update rules):
    euler_reverse  FRS: explicit reverse Euler. Cheap, approximate.
    perstep_fp     FlowDAgger: reverse-Euler guess + per-step fixed-point refinement.
    fixed_point    UniSteer: per-step fixed-point iteration from the known point.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

INVERSION_METHODS = ("euler_reverse", "perstep_fp", "fixed_point")


@dataclass
class Ctx:
    obs: dict                 # raw policy obs
    state: np.ndarray         # robot state used by the action transforms
    payload: Any = None       # backend-specific (pi0 Observation, ...)
    cache: dict = field(default_factory=dict)


def _pad_batch(x: np.ndarray, b: int) -> tuple[np.ndarray, int]:
    n = x.shape[0]
    if n % b == 0:
        return x, n
    pad = b - n % b
    return np.concatenate([x, np.repeat(x[-1:], pad, axis=0)], axis=0), n


class FlowBackend:
    """Batched denoise / invert on top of jitted flow functions."""

    def _run(self, fn_name: str, ctx: Ctx, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, np.float32)
        Xp, n = _pad_batch(X, self.batch)
        fn = self._fns[fn_name]
        outs = []
        for s in range(0, Xp.shape[0], self.batch):
            y = fn(self.inverter._state, ctx.payload.rep, self._jnp.asarray(Xp[s:s + self.batch]))
            outs.append(np.asarray(y, dtype=np.float32))
        return np.concatenate(outs, axis=0)[:n]

    def denoise(self, ctx: Ctx, Z: np.ndarray) -> np.ndarray:
        return self._run("denoise", ctx, Z)

    def invert(self, ctx: Ctx, X: np.ndarray, method: str) -> np.ndarray:
        if method not in INVERSION_METHODS:
            raise ValueError(f"method must be one of {INVERSION_METHODS}")
        return self._run(method, ctx, X)

    def sample_noise(self, rng: np.random.Generator, n: int = 1) -> np.ndarray:
        return rng.standard_normal((n, self.H, self.internal_dim)).astype(np.float32)
