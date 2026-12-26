"""avoiding_pi05 (inversion) step 2 (GPU, conda env pusht): the same measurements on B3's small state policies.

    <pusht python> -m experiments.multimodal_policies.avoiding_pi05.invert_small --states runs/multimodal_policies/avoiding_pi05/inversion/states.npz --name flow_s0_k2 --out runs/multimodal_policies/avoiding_pi05/inversion/full/flow_s0_k2.npz"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiments.multimodal_policies.pusht.policy import KSTEP
from experiments.multimodal_policies.avoiding.data import obs_of
from experiments.multimodal_policies.avoiding.policy import Policy
from experiments.multimodal_policies.avoiding.sim import STEP
from experiments.multimodal_policies.avoiding_pi05.inversion_common import (EDIT, EDITS, K, N_OWN, load_states, rel_err, shared_noise,
    swap_demos, wrong_index)


@torch.no_grad()
def invert(pol, des, cur, x, it=60):
    """As B3's shared_direction.invert: damped fixed point per Euler step; x in normalised units."""
    o = torch.as_tensor(obs_of(des, cur)).to(pol.dev)
    x = torch.as_tensor(np.asarray(x), dtype=torch.float32, device=pol.dev)
    for k in reversed(range(KSTEP)):
        t, y = torch.full((len(x),), 1 - k / KSTEP, device=pol.dev), x
        for _ in range(it):
            x = 0.5 * x + 0.5 * (y + pol.net(x, t, o) / KSTEP)
    return x.cpu().numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--states", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    out = Path(a.out)
    assert not out.exists(), f"{out} exists"
    out.parent.mkdir(parents=True, exist_ok=True)
    S, t0 = load_states(a.states, a.limit), time.monotonic()
    pol = Policy(f"runs/multimodal_policies/avoiding/models/{a.name}.pt")
    n, H = len(S["row"]), 16
    Zs, wrong = shared_noise(H, 2), wrong_index(S)
    dec = lambda i, z: pol(S["des"][i], S["cur"][i], z) / STEP
    rep = lambda k: np.repeat(np.arange(n), k)
    X_demo = (S["act"][:, :H] / STEP).astype(np.float32)
    X = dec(rep(K), np.tile(Zs, (n, 1, 1))).reshape(n, K, H, 2)
    det = float(np.abs(dec(rep(1), Zs[:1].repeat(n, 0)) - X[:, 0]).max())
    base = X[:, 0]
    E = np.stack([base] * 4, 1)
    for j, (_, d, s) in enumerate(EDITS):
        E[:, j, :, d] += s * EDIT
    B = np.concatenate([X_demo[:, None], X_demo[wrong][:, None], X[:, :N_OWN], E], 1)
    m = B.shape[1]
    Z = invert(pol, S["des"][rep(m)], S["cur"][rep(m)], B.reshape(-1, H, 2)).reshape(n, m, H, 2)
    D = dec(rep(m), Z.reshape(-1, H, 2)).reshape(n, m, H, 2)
    err = rel_err(D.reshape(-1, H, 2), B.reshape(-1, H, 2)).reshape(n, m)
    sw = np.concatenate(swap_demos(S))
    x_swap = dec(rep(len(sw)), np.tile(Z[sw, 0], (n, 1, 1))).reshape(n, len(sw), H, 2)
    e_ed = rel_err(D[:, 2 + N_OWN:].reshape(-1, H, 2), E.reshape(-1, H, 2), np.repeat(base[:, None], 4, 1).reshape(-1, H, 2)).reshape(n, 4)
    f = lambda v: np.asarray(v, np.float32)
    np.savez_compressed(out, x_demo=X_demo, noise=Zs, swap_right=np.repeat([False, True], [len(x) for x in swap_demos(S)]), cm_per_unit=np.array([100 * STEP] * 2), zero=np.zeros(2),
                        checks=json.dumps(dict(determinism=det)), z_demo=f(Z[:, 0]), err_demo=f(err[:, 0]), z_wrong=f(Z[:, 1]), err_wrong=f(err[:, 1]), z_own=f(Z[:, 2:2 + N_OWN]),
                        err_own=f(err[:, 2:2 + N_OWN]), z_edit=f(Z[:, 2 + N_OWN:]), err_edit=f(e_ed), x_samp=f(X), x_swap=f(x_swap), **{k: S[k] for k in ("demo", "row", "right", "dx", "gap", "des", "cur")})
    print(f"[avoiding_pi05] {a.name} DONE {time.monotonic() - t0:.0f}s determinism {det:.2g}; median round trip demo {np.median(err[:, 0]):.3f} own {np.median(err[:, 2:2 + N_OWN]):.3f}", flush=True)


if __name__ == "__main__":
    main()
