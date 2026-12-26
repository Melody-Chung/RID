"""truncated_noise shared pieces: the noise direction our map assigns to a hand direction, and half-space truncated sampling."""

import numpy as np
from scipy.special import ndtr, ndtri

R_ROWS = 10          # noise rows that carry the bias (executed rows 0-7 depend on rows near them; jacobian)
REF_UNITS = 0.25     # calibration point used for the per-axis noise/unit slope


def noise_dir(mapper, w, H, D, rows=R_ROWS):
    """Unit (H, D) noise direction for the world hand direction w (3,): dims 0-2 on rows 0..rows-1, each axis weighted by
    its calibrated noise-per-action-unit slope (sign-specific) and its action-unit-per-cm factor."""
    v = np.zeros((H, D), np.float32)
    for d, a in enumerate("xyz"):
        if abs(w[d]) < 1e-9:
            continue
        key = ("+" if w[d] > 0 else "-") + a
        slope = mapper.noise_for_units(key, REF_UNITS) / REF_UNITS          # noise per env unit
        units_per_cm = 1.0 / mapper.calib["axes"][key]["unit_per_step"]     # env units per (cm/step)
        v[:rows, d] = w[d] * slope * units_per_cm
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def truncated(rng, v, c, n=1):
    """n samples of N(0, I) conditioned on z.v >= c (v unit): replace the v-component by an upper-tail normal draw."""
    z = rng.standard_normal((n,) + v.shape).astype(np.float32)
    if c is None:
        return z
    u = rng.uniform(1e-12, 1.0, n)
    s = -ndtri(u * ndtr(-c))                              # s ~ N(0,1) | s >= c, precise in the far tail
    proj = (z * v[None]).reshape(n, -1).sum(1)
    return z + ((s - proj)[:, None, None] * v[None]).astype(np.float32)


def typ(z, dims=7):
    return float((z[..., :dims] ** 2).mean())
