"""vlm_command-once-weak, post hoc (not in the rule of DESIGN_once_weak.md): where does the noise − residual gap come from? Split by what the weak model answered on the residual route.

    python -m experiments.gripper_commands.vlm_command.decompose_weak > runs/gripper_commands/vlm_command/once_weak/report/decompose.md"""

import numpy as np
from scipy.stats import binomtest

from experiments.gripper_commands.vlm_command.analyze_weak import INFO, far, load


def main():
    W, A = load("runs/gripper_commands/vlm_command/once_weak/full")[0], load("runs/gripper_commands/vlm_command/once/full")[0]
    rate = lambda v: f"{sum(v)}/{len(v)} = {np.mean(v):.2f}" if v else "–"

    print("# vlm_command-once-weak, post hoc: split by the weak model's answer on the residual route\n")
    print("| info | starts | answer (residual route) | n | noise | residual | π0 alone | Astra's residual | only noise / only residual | p |\n|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for lab, keep in (("far", far), ("all", lambda k: True)):
        for i in ("pos", "img"):
            R, N = W[f"once_{i}_resid"], W[f"once_{i}_noise"]
            for c in ("none", "close"):
                K = [k for k in R if keep(k) and R[k]["command"] == c]
                n, r, p, a = ([bool(X[k]["success"]) for k in K] for X in (N, R, A["pi0"], A[f"once_{i}_resid"]))
                x, y = sum(u and not v for u, v in zip(n, r)), sum(v and not u for u, v in zip(n, r))
                print(f"| {INFO[i]} | {lab} | {c} | {len(K)} | {rate(n)} | {rate(r)} | {rate(p)} | {rate(a)} | {x} / {y} | {binomtest(x, x + y).pvalue if x + y else 1:.3g} |")
    print("\nTiming of the residual `close`, far starts:\n\n| commander | info | n close | start step, median [quartiles] | hand above object then, median (cm) | still > 5 cm above | closed on nothing |\n|---|---|---:|---|---:|---:|---:|")
    for who, X in (("weak", W), ("Astra", A)):
        for i in ("pos", "img"):
            V = [r for k, r in X[f"once_{i}_resid"].items() if far(k) and r["command"] == "close"]
            q = np.percentile([r["start_step"] for r in V], [50, 25, 75])
            h = [r["height_at_start"] for r in V]
            print(f"| {who} | {INFO[i]} | {len(V)} | {q[0]:.0f} [{q[1]:.0f}, {q[2]:.0f}] | {np.median(h):.1f} | {rate([x > 5 for x in h])} | {rate([bool(r['closed_on_nothing']) for r in V])} |")
    same = all(W[f"once_{i}_noise"][k]["success"] == A["noise_now"][k]["success"] for i in ("pos", "img") for k in A["noise_now"])
    steps = {(r["command"], r["start_step"]) for i in ("pos", "img") for r in W[f"once_{i}_noise"].values()}
    print(f"\nNoise route: the weak model's answers are {sorted(steps)}; same success on every start as the scripted `close` at step 0: {same}.")


if __name__ == "__main__":
    main()
