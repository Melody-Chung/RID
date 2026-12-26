"""pusht policy: 1-D temporal U-Net, flow matching (noise at t = 1, 10 Euler steps, as in pi0) or plain regression."""

import math

import numpy as np
import torch
from torch import nn

TP, KSTEP, OBS = 16, 10, 12


class Block(nn.Module):
    def __init__(self, i, o, c, k=5, g=8):
        super().__init__()
        self.a = nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.GroupNorm(g, o), nn.Mish())
        self.b = nn.Sequential(nn.Conv1d(o, o, k, padding=k // 2), nn.GroupNorm(g, o), nn.Mish())
        self.film = nn.Sequential(nn.Mish(), nn.Linear(c, 2 * o))
        self.skip = nn.Conv1d(i, o, 1) if i != o else nn.Identity()

    def forward(self, x, c):
        s, b = self.film(c)[..., None].chunk(2, 1)
        return self.b(self.a(x) * (1 + s) + b) + self.skip(x)


class UNet(nn.Module):
    def __init__(self, dims=(128, 256, 512), emb=256):
        super().__init__()
        self.emb = emb
        self.t = nn.Sequential(nn.Linear(emb, 4 * emb), nn.Mish(), nn.Linear(4 * emb, emb))
        self.o = nn.Sequential(nn.Linear(OBS, 4 * emb), nn.Mish(), nn.Linear(4 * emb, emb))
        c, (d0, d1, d2) = 2 * emb, dims
        self.d0 = nn.ModuleList([Block(2, d0, c), Block(d0, d0, c)])
        self.d1 = nn.ModuleList([Block(d0, d1, c), Block(d1, d1, c)])
        self.d2 = nn.ModuleList([Block(d1, d2, c), Block(d2, d2, c)])
        self.s0, self.s1 = nn.Conv1d(d0, d0, 3, 2, 1), nn.Conv1d(d1, d1, 3, 2, 1)
        self.mid = nn.ModuleList([Block(d2, d2, c), Block(d2, d2, c)])
        self.u1, self.u0 = nn.ConvTranspose1d(d2, d1, 4, 2, 1), nn.ConvTranspose1d(d1, d0, 4, 2, 1)
        self.r1 = nn.ModuleList([Block(2 * d1, d1, c), Block(d1, d1, c)])
        self.r0 = nn.ModuleList([Block(2 * d0, d0, c), Block(d0, d0, c)])
        self.out = nn.Sequential(nn.Conv1d(d0, d0, 5, padding=2), nn.GroupNorm(8, d0), nn.Mish(), nn.Conv1d(d0, 2, 1))

    def forward(self, x, t, o):
        """x (B, 16, 2), t (B,), o (B, 12) -> (B, 16, 2)."""
        h = self.emb // 2
        f = torch.exp(torch.arange(h, device=x.device) * (-math.log(10000) / (h - 1)))
        e = t[:, None] * 1000 * f
        c = torch.cat([self.t(torch.cat([e.sin(), e.cos()], -1)), self.o(o)], -1)

        def run(bs, x):
            for b in bs:
                x = b(x, c)
            return x
        a0 = run(self.d0, x.transpose(1, 2))
        a1 = run(self.d1, self.s0(a0))
        y = run(self.mid, run(self.d2, self.s1(a1)))
        y = run(self.r1, torch.cat([self.u1(y), a1], 1))
        y = run(self.r0, torch.cat([self.u0(y), a0], 1))
        return self.out(y).transpose(1, 2)


def loss_fn(net, o, a, kind):
    if kind == "regress":
        return ((net(torch.zeros_like(a), torch.zeros(len(a), device=a.device), o) - a) ** 2).mean()
    z = torch.randn_like(a)
    t = torch.distributions.Beta(1.5, 1.0).sample((len(a),)).to(a.device) * 0.999 + 0.001      # pi0's schedule
    x = t[:, None, None] * z + (1 - t[:, None, None]) * a
    return ((net(x, t, o) - (z - a)) ** 2).mean()


class Policy:
    """obs (N, 12) + noise (N, 16, 2) -> target positions in px (N, 16, 2)."""

    def __init__(self, path, device="cuda"):
        if device == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.12)        # 2 GB: the card is shared
        ck = torch.load(path, map_location=device, weights_only=True)
        self.kind, self.name, self.dev = ck["kind"], ck["name"], device
        self.net = UNet().to(device).eval().requires_grad_(False)
        self.net.load_state_dict(ck["ema"])

    def raw(self, o, z):
        """Differentiable in z; normalised actions."""
        if self.kind == "regress":
            return self.net(torch.zeros_like(z), torch.zeros(len(z), device=z.device), o)
        x = z
        for i in range(KSTEP):
            x = x - self.net(x, torch.full((len(z),), 1 - i / KSTEP, device=z.device), o) / KSTEP
        return x

    @torch.no_grad()
    def __call__(self, o, z, bs=2048):
        o, z = (torch.as_tensor(np.asarray(v), dtype=torch.float32) for v in (o, z))
        out = [self.raw(o[i:i + bs].to(self.dev), z[i:i + bs].to(self.dev)).cpu() for i in range(0, len(o), bs)]
        return (torch.cat(out).numpy().astype(np.float64) + 1) * 256

    def jacobian(self, o, z):
        """d (normalised actions, first 8 rows) / d noise: (32, 8, 2) for one state and one draw."""
        o = torch.as_tensor(o, dtype=torch.float32, device=self.dev)[None]
        z = torch.as_tensor(z, dtype=torch.float32, device=self.dev)
        J = torch.autograd.functional.jacobian(lambda v: self.raw(o, v[None])[0, :8], z, vectorize=True)     # (8, 2, 16, 2)
        return J.reshape(8, 2, 32).permute(2, 0, 1).cpu().numpy()

    def jacobians(self, o, z, bs=160):
        """The same for many states at once: o (N, 12), z (N, 16, 2) -> (N, 32, 8, 2). One copy per output, one backward pass."""
        n = len(o)
        o = torch.as_tensor(np.repeat(o, 16, 0), dtype=torch.float32, device=self.dev)
        z = torch.as_tensor(np.repeat(z, 16, 0), dtype=torch.float32, device=self.dev)
        pick, g = torch.arange(16, device=self.dev).repeat(n), []
        for i in range(0, len(o), bs):
            v = z[i:i + bs].clone().requires_grad_(True)
            y = self.raw(o[i:i + bs], v)[:, :8].reshape(len(v), 16)
            g.append(torch.autograd.grad(y.gather(1, pick[i:i + bs, None]).sum(), v)[0].cpu())
        return torch.cat(g).reshape(n, 16, 32).permute(0, 2, 1).reshape(n, 32, 8, 2).numpy()
