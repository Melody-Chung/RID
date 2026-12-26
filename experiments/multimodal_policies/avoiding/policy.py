"""avoiding policy: pusht's 1-D U-Net and flow-matching loss, with a 6-number observation. Actions leave in metres."""

import numpy as np
import torch
from torch import nn

from experiments.multimodal_policies.pusht.policy import KSTEP, UNet, loss_fn  # noqa: F401
from experiments.multimodal_policies.avoiding.data import TP, obs_of
from experiments.multimodal_policies.avoiding.sim import STEP

OBS = 6


def make_net():
    net = UNet()
    net.o[0] = nn.Linear(OBS, net.o[0].out_features)
    return net


class Policy:
    """state: desired (N, 2) and current (N, 2) position; noise (N, 16, 2) -> increments of the desired position in m (N, 16, 2)."""

    def __init__(self, path, device="cuda"):
        if device == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.15)        # the card is shared
        ck = torch.load(path, map_location=device, weights_only=True)
        self.name, self.dev = ck["name"], device
        self.net = make_net().to(device).eval().requires_grad_(False)
        self.net.load_state_dict(ck["ema"])

    @torch.no_grad()
    def __call__(self, des, cur, z, bs=4096):
        o = torch.as_tensor(obs_of(des, cur))
        z = torch.as_tensor(np.asarray(z), dtype=torch.float32)
        out = []
        for i in range(0, len(o), bs):
            x, ob = z[i:i + bs].to(self.dev), o[i:i + bs].to(self.dev)
            for k in range(KSTEP):
                x = x - self.net(x, torch.full((len(x),), 1 - k / KSTEP, device=self.dev), ob) / KSTEP
            out.append(x.cpu())
        return torch.cat(out).numpy().astype(np.float64) * STEP


def noise(streams, chunk, k=1):
    """(N, k, 16, 2); one generator per (stream, chunk), so every arm of an episode sees the same noise."""
    return np.stack([np.random.default_rng([int(s), int(chunk)]).standard_normal((k, TP, 2)) for s in streams]).astype(np.float32)
