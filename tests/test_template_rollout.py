"""template_transfer (closed loop) analysis on synthetic trajectories with known shapes: drift, stall, stop-and-go."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.noise_action_map.template_transfer.analyze_rollout import analyze, pattern

K, T = 10, 200


def series(kind):
    t = np.arange(T, dtype=float)
    if kind == "drift":
        return 0.002 * t
    if kind == "stall":
        return 0.1 * (1 - np.exp(-t / 20))
    if kind == "steps":     # moves only in the first 3 steps of every chunk
        per_step = np.where(t % K < 3, 0.006, 0.0)
        return np.cumsum(per_step)
    return np.zeros(T)


class PatternTests(unittest.TestCase):
    def test_drift_stall_and_steps_are_told_apart(self):
        drift, stall, steps = (pattern(series(k), K, 0, T) for k in ("drift", "stall", "steps"))
        self.assertAlmostEqual(drift["late_over_early"], 1.0, places=2)
        self.assertLess(drift["chunk_cv"], .05)
        self.assertLess(stall["late_over_early"], .1)
        self.assertGreater(steps["in_chunk_cm"][0], 0.5)
        self.assertAlmostEqual(steps["in_chunk_cm"][5], 0.0)
        self.assertAlmostEqual(steps["late_over_early"], 1.0, delta=.15)

    def test_report_from_rollouts_file(self):
        rows = [("baseline", "none", "zero"), ("direct", "+y", "drift"), ("transfer", "+y", "steps"),
                ("naive", "+y", "stall")]
        traj = np.full((len(rows), T, 8), np.nan, np.float32)
        for i, (_, _, kind) in enumerate(rows):
            traj[i, :, 1] = series(kind)
            traj[i, :, 0] = 0.3
            traj[i, :, 2] = 0.9
        meta = dict(task="toy", prompt="p", same_task=False, arms=["baseline", "direct", "transfer", "naive"],
                    args=dict(exec_steps=K, steer_from=0, steer_until=10 ** 6, max_t=T, alpha=.25))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rollouts.npz"
            np.savez(path, meta_json=np.asarray(json.dumps(meta)), traj=traj,
                     seed=np.zeros(len(rows), int), arm=np.asarray([r[0] for r in rows]),
                     direction=np.asarray([r[1] for r in rows]), success=np.zeros(len(rows), bool),
                     steps=np.full(len(rows), T))
            report = analyze(path, plots=False)
            by = {(r["arm"], r["direction"]): r for r in report["rows"]}
            self.assertIn(("baseline", "+y"), by)
            self.assertAlmostEqual(by[("direct", "+y")]["total_cm"], 0.002 * (T - 1) * 100, places=3)
            self.assertLess(by[("naive", "+y")]["late_over_early"], .1)
            self.assertTrue((Path(tmp) / "summary.md").is_file())


if __name__ == "__main__":
    unittest.main()
