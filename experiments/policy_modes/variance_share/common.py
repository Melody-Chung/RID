"""variance_share shared pieces: models, state sets, noise draws, env actions -> hand displacement."""

import glob
import json
from pathlib import Path

import numpy as np

from experiments.policy_modes.mode_commitment.common import LIBERO_LANG, ROOT
from rid.deps import PI0_LIBERO, PI05_LIBERO

MODELS = {"pi0": ("pi0_libero", PI0_LIBERO),
          "pi05": ("pi05_libero", PI05_LIBERO)}
SETS = ("unseen", "trained")
PROBE = ROOT / "rid/assets/pi0_libero_mapper.json"
ROWS, U = 8, 7                                # executed rows, used action dims
N_SAMP, N_PUSH = 256, 8
CS = np.array([0, -1, 1, -2, 2, -3, 3, -4, 4], np.float32)
DIMS = ("x", "y", "z", "rx", "ry", "rz", "grip")
H_MAX, D = 50, 32


def demo_sd():
    """sd of the env actions in the LIBERO training data (pi0.5's stats are of raw env actions; pi0's are of state-relative
    ones), used as the common action unit for both models."""
    st = json.load(open(MODELS["pi05"][1] / "assets/physical-intelligence/libero/norm_stats.json"))
    return np.array(st.get("norm_stats", st)["actions"]["std"])[:U]


def load_states(name, obs_root=ROOT / "runs/policy_modes/variance_share/obs"):
    """120 states: list of dict(obs, episode, task, src)."""
    out = []
    if name == "unseen":
        rows = []
        for f in sorted(glob.glob(str(ROOT / "runs/noise_action_map/jacobian/collect/*/*_ep*.npz"))):
            a = np.load(f)
            rows += [(f, i) for i in range(len(a["state"]))]
        pick = np.linspace(0, len(rows) - 1, 120).round().astype(int)
        cache = {}
        for j in pick:
            f, i = rows[j]
            if f not in cache:
                cache = {f: {k: np.load(f)[k] for k in ("front", "wrist", "state")}}
            a, task = cache[f], Path(f).parent.name
            out.append(dict(obs={"observation/image": a["front"][i], "observation/wrist_image": a["wrist"][i],
                                 "observation/state": a["state"][i].astype(np.float32), "prompt": LIBERO_LANG[task]},
                            episode=f"{task}/{Path(f).stem}", task=task, src=(f, i)))
    else:
        a = np.load(Path(obs_root) / "trained_states.npz")
        for i in range(len(a["t"])):
            ep = str(a["episode"][i])
            out.append(dict(obs={"observation/image": a["front"][i], "observation/wrist_image": a["wrist"][i],
                                 "observation/state": a["state"][i], "prompt": str(a["prompt"][i])},
                            episode=ep, task=ep.split("/")[0], src=("trained", i)))
    return out


def draws():
    """The same noises for every state and both models (cut to H rows): ordinary, cut to +-2 sd, and the push bases."""
    rng = np.random.default_rng(20261218)
    Z = rng.standard_normal((N_SAMP, H_MAX, D)).astype(np.float32)
    T = Z.copy()
    while (bad := np.abs(T) > 2).any():
        T[bad] = rng.standard_normal(int(bad.sum()))
    P = rng.standard_normal((N_PUSH, H_MAX, D)).astype(np.float32)
    return Z, T, P


class Cm:
    """Env actions (..., >= 8 rows, 7) -> 8-step hand displacement (..., 3) cm. Vectorised copy of the vlm_planner mapper's
    predicted_motion: piecewise linear, one cm-per-unit constant per axis and sign."""

    CACHE = ROOT / "runs/policy_modes/variance_share/mapper_constants.json"        # calibrate() takes ~70 s, its constants never change

    def __init__(self):
        if not self.CACHE.exists():
            from rid.mapper import calibrate
            ax = calibrate(PROBE)["axes"]
            self.CACHE.write_text(json.dumps({s: [ax[s + a]["unit_per_step"] for a in "xyz"] for s in "+-"}))
        c = json.loads(self.CACHE.read_text())
        self.pos, self.neg = np.array(c["+"]), np.array(c["-"])

    def __call__(self, E):
        A = np.asarray(E, np.float64)[..., :ROWS, :3]
        return (A.clip(min=0) * self.pos + A.clip(max=0) * self.neg).sum(-2)

    def slope(self, e):
        """d displacement[k] / d e[r, k] at env actions e (8, >= 3): (8, 3)."""
        return np.where(np.asarray(e)[:ROWS, :3] >= 0, self.pos, self.neg)
