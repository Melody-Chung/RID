"""mode_commitment shared CPU helpers: state lists, splits, mode labelling (primitives/noise_diversity definition), probes, Ledoit-Wolf.

Time convention: OpenPI integrates t: 1 (noise) -> 0 (action), x_t = t*z + (1-t)*a, Euler step dt = 1/K.
We index by k = number of Euler steps done: x_0 = z (t=1), x_K = action (t=0), t_k = 1 - k/K, tau_k = k/K.
"""

import glob
import json
from pathlib import Path

import numpy as np

from rid.deps import DROID, PI0_LIBERO, ROOT

MODELS = {
    # name: (openpi config, checkpoint, data, used action dims)
    "pi05_droid": ("pi05_droid", DROID / "pi05_droid", "droid", 8),
    "pi0_droid": ("pi0_droid", DROID / "pi0_droid", "droid", 8),
    "pi0_libero": ("pi0_libero", PI0_LIBERO, "libero", 7),
}
LIBERO_LANG = {"libero_90_33": "close the microwave",
               "libero_90_46": "pick up the alphabet soup and put it in the basket",
               "libero_90_58": "pick up the ketchup and put it in the tray"}
R_EXEC, H_EXEC = 10, 8          # probe block rows 0-9; hand displacement over 8 executed steps


# ------------------------------------------------------------------ states and splits
def load_states(data):
    """Returns list of dicts: obs (OpenPI input dict), episode (str), extra (for displacement)."""
    out = []
    if data == "droid":
        F = np.load(ROOT / "runs/policy_modes/noise_diversity/finetuned/frames.npz")
        for i in range(len(F["t"])):
            obs = {"observation/exterior_image_1_left": F["front"][i], "observation/wrist_image_left": F["wrist"][i],
                   "observation/joint_position": F["joint"][i].astype(np.float32),
                   "observation/gripper_position": F["gripper"][i].astype(np.float32), "prompt": str(F["prompt"][i])}
            out.append(dict(obs=obs, episode=f"droid_{int(F['episode'][i])}", q0=F["joint"][i].astype(np.float64)))
    else:
        for f in sorted(glob.glob(str(ROOT / "runs/noise_action_map/jacobian/collect/*/*_ep*.npz"))):
            task = Path(f).parent.name
            a = np.load(f)
            for i in range(len(a["state"])):
                obs = {"observation/image": a["front"][i], "observation/wrist_image": a["wrist"][i],
                       "observation/state": a["state"][i].astype(np.float32), "prompt": LIBERO_LANG[task]}
                out.append(dict(obs=obs, episode=f"{task}/{Path(f).stem}"))
    return out


def make_splits(path):
    """50/50 dev/test by episode (LIBERO: stratified by task), seed 0."""
    path = Path(path)
    if path.exists():
        return json.load(open(path))
    res = {}
    rng = np.random.default_rng(0)
    for name, (_, _, data, _) in MODELS.items():
        if data in res:
            continue
        eps = [s["episode"] for s in load_states(data)]
        uniq = sorted(set(eps))
        groups = {}
        for e in uniq:
            groups.setdefault(e.split("/")[0] if data == "libero" else "all", []).append(e)
        dev_eps = set()
        for g in groups.values():
            g = list(rng.permutation(g))
            dev_eps |= set(g[:len(g) // 2])
        res[data] = dict(dev=[i for i, e in enumerate(eps) if e in dev_eps],
                         test=[i for i, e in enumerate(eps) if e not in dev_eps],
                         dev_episodes=sorted(dev_eps))
    json.dump(res, open(path, "w"), indent=1)
    return res


# ------------------------------------------------------------------ displacement
class Displacer:
    """Final env actions (n, >=8 rows, dims) -> hand displacement (n, 3) cm and gripper sign (n,)."""

    def __init__(self, data):
        self.data = data
        if data == "droid":
            self.calib = json.load(open(ROOT / "runs/policy_modes/noise_diversity/finetuned/calib.json"))
        else:
            from rid.mapper import NoiseMapper, calibrate
            self.mapper = NoiseMapper(calibrate(ROOT / "rid/assets/pi0_libero_mapper.json"), 50, 32)

    def __call__(self, E, st):
        if self.data == "droid":
            from rid.droid_data import fk
            tool = self.calib["fk_tool"]
            v = np.clip(E[:, :H_EXEC, :7], -1, 1)
            q = st["q0"][None, None] + np.cumsum(v * np.asarray(self.calib["jv_scale"]), axis=1)
            D = (fk(q[:, -1], tool) - fk(st["q0"], tool)[None]) * 100
            g = np.where(E[:, :H_EXEC, 7].mean(1) > 0.5, 1, -1)
        else:
            D = np.array([[self.mapper.predicted_motion(e[:H_EXEC])[ax] for ax in ("x", "y", "z")] for e in E])
            g = np.where(E[:, :H_EXEC, 6].mean(1) > 0, 1, -1)
        return D, g


# ------------------------------------------------------------------ modes (primitives / noise_diversity definition)
def kmeans2(D, iters=30):
    c = D - D.mean(0)
    u = np.linalg.svd(c, full_matrices=False)[2][0]
    lab = (c @ u > 0).astype(int)
    for _ in range(iters):
        if lab.min() == lab.max():
            break
        mu = np.stack([D[lab == k].mean(0) for k in (0, 1)])
        new = np.argmin(((D[:, None] - mu[None]) ** 2).sum(-1), 1)
        if (new == lab).all():
            break
        lab = new
    return lab


class Modes:
    """Fit on (D, g) of the natural samples. label 1 = minority mode. choice = primitives 'real choice'
    (minority >= 20 %, gap >= 2 cm or a gripper split); rare = 2-20 % minority with the same separation."""

    def __init__(self, D, g, min_frac=0.2, gap_cm=2.0, rare_frac=0.02):
        gfrac = float((g > 0).mean())
        gmin = min(gfrac, 1 - gfrac)
        self.gpos_is_B = gfrac < 0.5
        lab = kmeans2(D)
        if lab.mean() > 0.5:
            lab = 1 - lab
        mu = np.stack([D[lab == k].mean(0) for k in (0, 1)]) if 0 < lab.mean() < 1 else np.stack([D.mean(0)] * 2)
        gap_m, p_m = float(np.linalg.norm(mu[0] - mu[1])), float(lab.mean())
        motion_mode = gap_m >= gap_cm and p_m >= rare_frac and lab.sum() >= 8
        # noise_diversity order: a >= 20 % gripper split first, then motion 2-means, then a rare gripper split
        if gmin >= min_frac or (not motion_mode and gmin >= rare_frac and gmin * len(g) >= 8):
            self.kind = "gripper"
            lab = self._glab(g)
            self.mu = np.stack([D[lab == k].mean(0) for k in (0, 1)])
        else:
            self.kind = "motion"
            self.mu = mu
        self.p_B = float(lab.mean())
        self.gap = float(np.linalg.norm(self.mu[0] - self.mu[1]))
        sep_ok = self.kind == "gripper" or self.gap >= gap_cm
        self.choice = bool(self.p_B >= min_frac and sep_ok)
        self.rare = bool((not self.choice) and rare_frac <= self.p_B < min_frac and sep_ok and lab.sum() >= 8)
        self.labels = lab

    def _glab(self, g):
        return ((g > 0) == self.gpos_is_B).astype(int)

    def __call__(self, D, g):
        if self.kind == "gripper":
            return self._glab(g)
        return np.argmin(((D[:, None] - self.mu[None]) ** 2).sum(-1), 1)


# ------------------------------------------------------------------ probes and statistics
def standardize_fit(X):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    return mu, sd


def logreg(X, y, lam=1.0, iters=30):
    """L2 logistic regression by Newton; X already standardized. Returns (w, b)."""
    n, d = X.shape
    Xb = np.concatenate([X, np.ones((n, 1))], 1)
    w = np.zeros(d + 1)
    R = lam * np.eye(d + 1)
    R[-1, -1] = 1e-6
    for _ in range(iters):
        z = np.clip(Xb @ w, -30, 30)
        p = 1 / (1 + np.exp(-z))
        g = Xb.T @ (p - y) + R @ w
        Hs = (Xb * (p * (1 - p))[:, None]).T @ Xb + R
        step = np.linalg.solve(Hs, g)
        w -= step
        if np.abs(step).max() < 1e-6:
            break
    return w[:-1], w[-1]


def auc(score, y):
    y = np.asarray(y).astype(bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = np.argsort(np.argsort(score, kind="stable"), kind="stable") + 1.0
    # average ranks for ties
    _, inv, cnt = np.unique(score, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r)
    r = (sums / cnt)[inv]
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def cv_auc(X, y, folds=5, lam=1.0, seed=0):
    """Stratified k-fold CV AUC of a standardized L2 logistic probe."""
    y = np.asarray(y).astype(int)
    if y.sum() < folds or (1 - y).sum() < folds:
        return float("nan")
    rng = np.random.default_rng(seed)
    fold = np.empty(len(y), int)
    for c in (0, 1):
        idx = rng.permutation(np.flatnonzero(y == c))
        fold[idx] = np.arange(len(idx)) % folds
    score = np.empty(len(y))
    for f in range(folds):
        tr, te = fold != f, fold == f
        mu, sd = standardize_fit(X[tr])
        w, b = logreg((X[tr] - mu) / sd, y[tr], lam)
        score[te] = ((X[te] - mu) / sd) @ w + b
    return auc(score, y)


def ledoit_wolf(X):
    X = X - X.mean(0)
    n, p = X.shape
    S = X.T @ X / n
    m = np.trace(S) / p
    d2 = ((S - m * np.eye(p)) ** 2).sum() / p
    b2bar = ((np.einsum("ij,ij->i", X, X) ** 2).sum() - n * (S ** 2).sum()) / (n ** 2 * p)
    b2 = min(b2bar, d2)
    s = b2 / d2 if d2 > 0 else 1.0
    return s * m * np.eye(p) + (1 - s) * S


class Maha:
    def __init__(self, X):
        self.mu = X.mean(0)
        self.P = np.linalg.inv(ledoit_wolf(X))
        self.ref = float(np.median(self(X)))

    def __call__(self, Y):
        d = Y - self.mu
        return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", d, self.P, d), 0))


def jerk(A):
    """A (n, rows, dims) normalized motion actions -> mean |2nd difference| per sample."""
    return np.abs(A[:, 2:] - 2 * A[:, 1:-1] + A[:, :-2]).mean((1, 2))


def boot_ci(v, n=1000, seed=0, stat=np.median):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)])
    if len(v) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    bs = [stat(v[rng.integers(0, len(v), len(v))]) for _ in range(n)]
    return float(stat(v)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
