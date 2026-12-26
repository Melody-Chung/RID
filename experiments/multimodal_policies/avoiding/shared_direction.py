"""avoiding follow-up (open loop): is there one noise vector that moves the hand the same way at every state (flow_inversion 1c / direction_templates on Avoiding)?

    python -m experiments.multimodal_policies.avoiding.shared_direction --name flow_s0_k2

States: every re-plan of the policy's own episodes (part B, arm "new"); directions are fitted on one half of the episodes and
tested on the other half. Displacement = sum of the 5 executed increments of the desired position (cm).
  regression  b_s = cov(noise, displacement) at state s over 256 noises; cosine of b_s between states; shared push w = mean b_s
  push        noise component along w set to +c against -c (fresh noise elsewhere): half the difference of the displacement
  inversion   direction_templates's recipe: own chunk +- 0.25 on one action dim, inverted to noise (fixed point per Euler step), dz = z_dir - z_none
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.multimodal_policies.pusht.policy import KSTEP
from experiments.multimodal_policies.avoiding.data import obs_of
from experiments.multimodal_policies.avoiding.policy import Policy, noise
from experiments.multimodal_policies.avoiding.rollout import EXEC
from experiments.multimodal_policies.avoiding.sim import LEVEL_Y, STEP

REG = ("start", "before row 1", "row 1 to 2", "row 2 to 3", "after row 3")
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
disp = lambda a: 100 * a[:, :EXEC].sum(1)                       # (N, 16, 2) m -> (N, 2) cm


def states(root, name, per=12):
    z = np.load(root / "part_b" / f"{name}.npz")
    S = []
    for e in range(50):                                          # 50 different noise streams (row 1, early)
        des, cur = z["new_des"][e], z["new_path"][e]
        n = int((~np.isnan(cur[:, 0])).sum())
        for t in range(0, n - 1, EXEC):
            y = cur[t, 1]
            S.append((e, 0 if t == 0 else 1 + int(np.searchsorted(LEVEL_Y, y, side="right")), *des[t], *cur[t]))
    S, rng, keep = np.array(S, float), np.random.default_rng(0), []
    for r in range(5):                                           # at most `per` states per region and half
        for h in (0, 1):
            i = np.flatnonzero((S[:, 1] == r) & (S[:, 0] % 2 == h))
            keep += list(rng.permutation(i)[: (1 if r == 0 else per)])
    return S[np.sort(keep)]


@torch.no_grad()
def invert(pol, des, cur, a, it=40):
    o = torch.as_tensor(obs_of(des, cur)).to(pol.dev)
    x = torch.as_tensor(a / STEP, dtype=torch.float32, device=pol.dev)
    for k in reversed(range(KSTEP)):
        t, y = torch.full((len(x),), 1 - k / KSTEP, device=pol.dev), x
        for _ in range(it):
            x = 0.5 * x + 0.5 * (y + pol.net(x, t, o) / KSTEP)
    return x.cpu().numpy()


def cosines(B, reg):
    C = unit(B) @ unit(B).T
    iu = np.triu_indices(len(B), 1)
    same = reg[iu[0]] == reg[iu[1]]
    return dict(all=float(np.median(C[iu])), same_region=float(np.median(C[iu][same])), other_region=float(np.median(C[iu][~same])),
                negative=float((C[iu] < 0).mean()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--root", default="runs/multimodal_policies/avoiding")
    p.add_argument("--out", default="runs/multimodal_policies/avoiding/shared_direction")
    a = p.parse_args()
    root, f = Path(a.root), Path(a.out) / f"{a.name}.json"
    if f.exists():
        raise SystemExit(f"{f} exists")
    pol, S = Policy(root / "models" / f"{a.name}.pt"), states(root, a.name)
    ep, reg, des, cur = S[:, 0].astype(int), S[:, 1].astype(int), S[:, 2:4], S[:, 4:6]
    tr, te = ep % 2 == 0, ep % 2 == 1
    tr, te = tr | (reg == 0), te | (reg == 0)                    # the start state is the same for every episode
    n, K = len(S), 256
    rep = lambda x, k: np.repeat(x, k, 0)
    Z = noise(np.arange(K) + 40000, 0)[:, 0]
    D = disp(pol(rep(des, K), rep(cur, K), np.tile(Z, (n, 1, 1)))).reshape(n, K, 2)
    F = Z.reshape(K, -1) - Z.reshape(K, -1).mean(0)
    B = np.stack([np.einsum("kf,nk->nf", F, D[:, :, d] - D[:, :, d].mean(1, keepdims=True)) / K for d in (0, 1)])     # (2, n, 32) cm per sigma
    fit = np.array([[1 - ((D[s, :, d] - D[s, :, d].mean()) - F @ np.linalg.lstsq(F, D[s, :, d] - D[s, :, d].mean(), rcond=None)[0]).var() / D[s, :, d].var()
                     for s in range(n)] for d in (0, 1)])
    R = dict(name=a.name, states=n, per_region={REG[r]: int((reg == r).sum()) for r in range(5)}, sd_cm={}, cos={}, share_own_dim={}, linear_r2={}, push={})
    ch = np.zeros((16, 2))
    W = {}
    for d, nm in enumerate("xy"):
        R["sd_cm"][nm] = {REG[r]: float(np.median(D[reg == r, :, d].std(1))) for r in range(5)}
        R["cos"][nm] = cosines(B[d], reg)
        R["share_own_dim"][nm] = float(np.median((unit(B[d]).reshape(n, 16, 2)[:, :, d] ** 2).sum(1)))
        R["linear_r2"][nm] = float(np.median(fit[d]))
        W[nm] = unit(unit(B[d][tr]).mean(0))
        c = ch.copy()
        c[:, d] = 0.25
        W[nm + "_plain"] = c.reshape(-1)                         # template_transfer / row_profile: the same push on every chunk row of noise dim d, nothing fitted
    R["cos"]["x_vs_y"] = float(np.median((unit(B[0]) * unit(B[1])).sum(1)))
    R["cos"]["shared_vs_plain"] = {nm: float(W[nm] @ W[nm + "_plain"]) for nm in "xy"}
    # pushes on the held-out half
    i = np.flatnonzero(te)
    M = 16
    Zt = noise(np.arange(M) + 60000, 0)[:, 0].reshape(M, -1)
    rnd = unit(np.random.default_rng(5).standard_normal((len(i), 32)))
    for lab, V, d in [("x shared", np.tile(W["x"], (len(i), 1)), 0), ("x plain", np.tile(W["x_plain"], (len(i), 1)), 0), ("x own", unit(B[0][i]), 0), ("random", rnd, 0),
                      ("y shared", np.tile(W["y"], (len(i), 1)), 1), ("y plain", np.tile(W["y_plain"], (len(i), 1)), 1), ("y own", unit(B[1][i]), 1)]:
        for c in (1, 2, 4, 8):
            q = []
            for s in (1, -1):
                z = Zt[None] + (s * c - np.einsum("mf,nf->nm", Zt, V))[:, :, None] * V[:, None]
                q.append(disp(pol(rep(des[i], M), rep(cur[i], M), z.reshape(-1, 16, 2))).reshape(len(i), M, 2).mean(1))
            e = (q[0] - q[1]) / 2
            R["push"][f"{lab}|{c}"] = dict(hit=float((e[:, d] > 0).mean()), cm=float(np.median(e[:, d])), other_dim_cm=float(np.median(np.abs(e[:, 1 - d]))),
                                           by_region={REG[r]: [float((e[reg[i] == r, d] > 0).mean()), float(np.median(e[reg[i] == r, d]))] for r in range(5)})
    # direction_templates's recipe
    z0 = noise(ep + 1000 * np.arange(n), 7)[:, 0]
    A0, dz, lab, err, want = pol(des, cur, z0), [], [], [], []
    zn = invert(pol, des, cur, A0)
    R["invert_none_err"] = float(np.median(np.linalg.norm((pol(des, cur, zn) - A0).reshape(n, -1), axis=1) / np.linalg.norm(A0.reshape(n, -1), axis=1)))
    for d in (0, 1):
        for s in (1, -1):
            A = A0.copy()
            A[:, :, d] += s * 0.25 * STEP
            zi = invert(pol, des, cur, A)
            err.append(np.linalg.norm((pol(des, cur, zi) - A).reshape(n, -1), axis=1) / np.linalg.norm((A - A0).reshape(n, -1), axis=1))
            dz.append((zi - zn).reshape(n, -1))
    dz, err = np.stack(dz), np.stack(err)                        # (4, n, 32): x+, x-, y+, y-
    ok = (err < 0.2).all(0) & np.isfinite(dz).all((0, 2))
    R["inversion"] = dict(usable_states=float(ok.mean()), err_over_edit_median=float(np.median(err)), dz_norm_median=float(np.median(np.linalg.norm(dz, axis=-1))))
    if ok[tr].sum() > 5 and ok[te].sum() > 5:
        U = unit(dz[:, ok])
        G = np.einsum("anf,bmf->abnm", U, U)
        iu = np.triu_indices(ok.sum(), 1)
        R["inversion"]["cos_same"] = float(np.mean([G[k, k][iu].mean() for k in range(4)]))
        R["inversion"]["cos_other_axis"] = float(np.mean([G[k, j][iu].mean() for k in range(4) for j in range(4) if k // 2 != j // 2]))
        T = np.stack([dz[k][ok & tr].mean(0) for k in range(4)])
        R["inversion"]["classify"] = float(np.mean([(unit(dz[k][ok & te]) @ unit(T).T).argmax(1) == k for k in range(4)]))
        tmpl = []                                                # flow_inversion 1c: template added to new states' fresh noise, no inversion
        base = disp(pol(des[i], cur[i], z0[i]))
        for k in range(4):
            m = disp(pol(des[i], cur[i], z0[i] + T[k].reshape(16, 2)))
            tmpl.append((m - base)[:, k // 2] * (1 if k % 2 == 0 else -1))
        tmpl = np.stack(tmpl)
        R["inversion"].update(template_hit=float((tmpl > 0).mean()), template_over_direct=float(np.median(tmpl) / (100 * 0.25 * STEP * EXEC)), template_norm=float(np.linalg.norm(T, axis=1).mean()))
    f.write_text(json.dumps(R, indent=1))
    np.savez_compressed(f.with_suffix(".npz"), B=B, S=S, W=np.stack([W["x"], W["y"]]), D_sd=D.std(1))
    r = {k: v for k, v in R.items() if k != "push"}
    print(json.dumps(r), flush=True)
    for k, v in R["push"].items():
        print(k, f"hit {v['hit']:.2f} cm {v['cm']:.2f} other {v['other_dim_cm']:.2f}", {q: [round(x, 2) for x in w] for q, w in v["by_region"].items()}, flush=True)


if __name__ == "__main__":
    main()
