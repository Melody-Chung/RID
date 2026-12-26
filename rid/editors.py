"""Editors: given a state, the base noise z_base and a list of (direction,
alpha) requests, produce the action chunk to execute.

    direct          execute the edited reference ("prompt action") as-is
    inv:<name>      invert the reference back to noise, then denoise that
                    noise with the frozen policy.

Inversion editors used in flow_inversion, each following its published recipe:

    inv:frs         FRS: explicit reverse Euler (backend method euler_reverse).
                    Reference padded with 0 in the normalized internal space;
                    after inversion the padded noise dims are resampled from
                    N(0, I) (FRS Appendix D.3).
    inv:flowdagger  FlowDAgger: reverse-Euler guess + per-step fixed-point
                    refinement (perstep_fp, --fp-per-step, default 5).
                    Zero-padded reference, as for FlowDAgger's expert targets.
    inv:unisteer    UniSteer: per-step fixed-point iteration from the known
                    point (fixed_point, --unisteer-iters, default 16).
                    Zero-padded reference (the paper does not specify padding).

Low-level names remain available and use the global --pad-mode:
    inv:euler_reverse, inv:perstep_fp, inv:fixed_point
An optional ':clip3' suffix clips the recovered noise to +-3.

Every editor returns, per request, a dict with:
    actions (H,env_dim) executed env chunk, z (H,D) or None, ref (H,env_dim),
    recon_mse (env-space MSE between denoised chunk and reference, NaN for
    direct), clip_frac, latency_ms (amortised per request).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from rid.backend import INVERSION_METHODS
from rid.directions import edit_env_chunk

# name -> (backend method, reference padding, padded-noise handling)
PRESETS = {
    "frs": ("euler_reverse", "zero", "resample"),
    "flowdagger": ("perstep_fp", "zero", None),
    "unisteer": ("fixed_point", "zero", None),
}
PAPER_EDITORS = tuple(f"inv:{name}" for name in PRESETS)


@dataclass
class Request:
    direction: str
    alpha: float


def reference(backend, ctx, base_internal, base_env, req, edit_mode, pad_mode, segment_steps=5):
    """Prompt action for `req`, in env space and in the model's internal space."""
    ref_env, clip_frac = edit_env_chunk(base_env, req.direction, req.alpha, edit_mode, segment_steps)
    ref_int = backend.to_internal(ref_env, ctx.state)
    d = backend.env_dim
    if pad_mode == "keep_base":
        # Keep the model's own outputs on padding dims so that alpha=0
        # reproduces the base chunk exactly and its inversion should give back z_base.
        x = np.array(base_internal, np.float32, copy=True)
    elif pad_mode == "zero":
        x = np.zeros_like(np.asarray(base_internal, np.float32))
    else:
        raise ValueError(pad_mode)
    x[:, :d] = ref_int[:, :d]
    return ref_env, x, clip_frac


class DirectEditor:
    def __init__(self, edit_mode="offset", segment_steps=5):
        self.name, self.edit_mode, self.segment_steps = "direct", edit_mode, segment_steps

    def __call__(self, backend, ctx, z_base, base_internal, base_env, requests):
        out = []
        for r in requests:
            t0 = time.perf_counter()
            ref, cf = edit_env_chunk(base_env, r.direction, r.alpha, self.edit_mode, self.segment_steps)
            out.append(dict(actions=ref, z=None, ref=ref, recon_mse=np.nan, clip_frac=cf,
                            latency_ms=1e3 * (time.perf_counter() - t0)))
        return out


class InversionEditor:
    def __init__(self, method, edit_mode="offset", pad_mode="keep_base", clip=None, name=None,
                 pad_noise=None, seed=0, segment_steps=5):
        if method not in INVERSION_METHODS:
            raise ValueError(f"unknown inversion method {method!r}")
        self.method, self.edit_mode, self.pad_mode, self.clip = method, edit_mode, pad_mode, clip
        self.pad_noise, self.segment_steps = pad_noise, segment_steps
        self.rng = np.random.default_rng(seed)
        self.name = name or (f"inv:{method}" + (f":clip{clip:g}" if clip else ""))

    def __call__(self, backend, ctx, z_base, base_internal, base_env, requests):
        refs = [reference(backend, ctx, base_internal, base_env, r, self.edit_mode, self.pad_mode,
                          self.segment_steps) for r in requests]
        X = np.stack([ri for _, ri, _ in refs])
        t0 = time.perf_counter()
        Z = backend.invert(ctx, X, self.method)
        if self.pad_noise == "resample":
            d = backend.env_dim
            Z[..., d:] = self.rng.standard_normal(Z[..., d:].shape).astype(np.float32)
        if self.clip:
            Z = np.clip(Z, -self.clip, self.clip)
        t_inv = time.perf_counter() - t0
        Xr = backend.denoise(ctx, Z)
        out = []
        for i, (ref_env, _, cf) in enumerate(refs):
            a = backend.to_env(Xr[i], ctx.state)
            out.append(dict(actions=a, z=Z[i], ref=ref_env,
                            recon_mse=float(np.mean((a - ref_env) ** 2)), clip_frac=cf,
                            latency_ms=1e3 * t_inv / len(requests)))
        return out


def build_editors(spec: str, edit_mode: str, pad_mode: str, seed: int = 0, segment_steps: int = 5):
    """spec: comma list, e.g. 'direct,inv:frs,inv:flowdagger,inv:unisteer'."""
    editors = []
    for tok in [t.strip() for t in spec.split(",") if t.strip()]:
        if tok == "direct":
            editors.append(DirectEditor(edit_mode, segment_steps))
        elif tok.startswith("inv:"):
            parts = tok.split(":")
            clip = float(parts[2].replace("clip", "")) if len(parts) > 2 else None
            if parts[1] in PRESETS:
                method, pad, pad_noise = PRESETS[parts[1]]
                editors.append(InversionEditor(method, edit_mode, pad, clip, name=tok, pad_noise=pad_noise,
                                               seed=seed, segment_steps=segment_steps))
            else:
                editors.append(InversionEditor(parts[1], edit_mode, pad_mode, clip, name=tok, seed=seed,
                                               segment_steps=segment_steps))
        else:
            raise ValueError(f"unknown editor {tok!r}")
    return editors
