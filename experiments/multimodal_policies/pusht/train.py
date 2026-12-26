"""pusht training.  python -m experiments.multimodal_policies.pusht.train --data both --seed 0 --out runs/multimodal_policies/pusht/models"""

import argparse
import copy
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from experiments.multimodal_policies.pusht.policy import UNet, loss_fn


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--kind", default="flow", choices=("flow", "regress"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=60000)
    p.add_argument("--stop-at", type=int, default=0, help="snapshots only: end the run at this step (same schedule)")
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--root", default="runs/multimodal_policies/pusht/data")
    p.add_argument("--out", default="runs/multimodal_policies/pusht/models")
    a = p.parse_args()
    name = f"{a.kind}_{a.data}_s{a.seed}"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / f"{name}.pt").exists():
        print(f"{name} exists, skipped")
        return
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    d = np.load(Path(a.root) / f"{a.data}.npz")
    O, Y = torch.from_numpy(d["O"]).cuda(), torch.from_numpy(d["Y"]).cuda()
    net = UNet().cuda()
    ema = copy.deepcopy(net).requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), a.lr, betas=(0.95, 0.999), weight_decay=1e-6, fused=True)
    warm = min(500, a.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps)))))
    run = torch.compile(lambda o, y: loss_fn(net, o, y, a.kind))
    print(f"[pusht] {name}: {sum(x.numel() for x in net.parameters()) / 1e6:.1f} M parameters, {len(O)} windows, {a.steps} steps", flush=True)
    log, acc, t0 = [], 0.0, time.monotonic()
    for s in range(a.steps):
        i = torch.randint(len(O), (a.batch,), device="cuda")
        with torch.autocast("cuda", torch.bfloat16):
            loss = run(O[i], Y[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            w = min(0.9995, (1 + s) / (10 + s))
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - w)
        if s + 1 in (1000, 2000, 5000, 10000, 20000) and a.steps > s + 1:      # averaged weights on the way
            k = out / "snap" / f"{name}_k{(s + 1) // 1000}.pt"
            k.parent.mkdir(exist_ok=True)
            if not k.exists():                  # an evaluated snapshot is never replaced
                torch.save(dict(ema=ema.state_dict(), kind=a.kind, name=k.stem), k)
        if a.stop_at and s + 1 >= a.stop_at:
            print(f"===== TRAIN DONE {name} (stopped at {s + 1})", flush=True)
            return
        acc = acc + loss.detach()
        if (s + 1) % max(1, a.steps // 20) == 0:
            n = max(1, a.steps // 20)
            log.append([s + 1, float(acc) / n, time.monotonic() - t0])
            acc = 0.0
            print(f"[pusht] {name} step {s + 1} loss {log[-1][1]:.5f} {log[-1][2]:.0f}s", flush=True)
    torch.save(dict(ema=ema.state_dict(), kind=a.kind, name=name), out / f"{name}.pt")
    (out / f"{name}.json").write_text(json.dumps(dict(args=vars(a), log=log)))
    print(f"===== TRAIN DONE {name}", flush=True)


if __name__ == "__main__":
    main()
