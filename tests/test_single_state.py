import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.noise_action_map.direction_templates.analyze_single_state import alpha_at, analyze, classify, calibrate

DIRS = ["+x", "-x", "+y", "-y", "+z", "-z", "+rx", "-rx", "+ry", "-ry", "+rz", "-rz"]
AXIS = {"x": 0, "y": 1, "z": 2, "rx": 3, "ry": 4, "rz": 5}


def unit(d):
    v = np.zeros(6)
    v[AXIS[d[1:]]] = 1.0 if d[0] == "+" else -1.0
    return v


def write_fake(path, S=2, N=60, H=50, Dint=32, alphas=(0.02, 0.05, 0.1, 0.25, 0.5)):
    rng = np.random.default_rng(0)
    A = np.asarray(alphas)
    arr = {k: [] for k in ("s_t", "s_hand", "s_z_base", "s_z_none", "s_base_env", "s_image", "e_z", "e_actions",
                           "e_disp", "e_rot", "e_grip", "e_recon", "g_z", "g_actions", "g_disp", "g_rot", "g_grip")}
    for s in range(S):
        z_none = rng.standard_normal((H, Dint))
        base = rng.uniform(-.2, .2, (H, 7))
        ez = np.zeros((12, len(A), H, Dint))
        motion = np.zeros((12, len(A), 6))
        for i, d in enumerate(DIRS):
            u = unit(d)
            ez[i] = z_none
            ez[i, :, :, :6] += 50 * A[:, None, None] * u[None, None, :]
            motion[i] = A[:, None] * u[None] * (0.1 if AXIS[d[1:]] < 3 else 0.5)
        # Gaussian samples: half move like +x at alpha 0.1, half like -rz at alpha 0.05
        gm = np.zeros((N, 6))
        gm[: N // 2] = 0.1 * unit("+x") * 0.1
        gm[N // 2:] = 0.05 * unit("-rz") * 0.5
        gm += 1e-5 * rng.standard_normal(gm.shape)
        gact = base[None] + np.zeros((N, H, 7))
        gact[: N // 2, :, 0] += 0.1
        gact[N // 2:, :, 5] -= 0.1
        for k, v in dict(s_t=10 * s, s_hand=np.zeros(3), s_z_base=rng.standard_normal((H, Dint)), s_z_none=z_none,
                         s_base_env=base, s_image=np.zeros((8, 8, 3), np.uint8), e_z=ez,
                         e_actions=np.zeros((12, len(A), H, 7)), e_disp=motion[..., :3], e_rot=motion[..., 3:],
                         e_grip=np.zeros((12, len(A))), e_recon=np.zeros((12, len(A))),
                         g_z=rng.standard_normal((N, H, Dint)), g_actions=gact, g_disp=gm[:, :3], g_rot=gm[:, 3:],
                         g_grip=np.zeros(N)).items():
            arr[k].append(v)
    meta = dict(task="fake", prompt="fake", suite="libero_goal", task_id=0, episode_seed=0, method="inv:flowdagger",
                directions=DIRS, alphas=list(alphas), ref_alpha=0.25, samples=N, exec_steps=10, H=H,
                args=dict(num_steps=10))
    np.savez(path, meta_json=np.asarray(json.dumps(meta)), **{k: np.asarray(v) for k, v in arr.items()})


class SingleStateTests(unittest.TestCase):
    def test_alpha_at(self):
        self.assertEqual(alpha_at([0.1, 0.2], [2.0, 4.0], 1), "floor")
        self.assertAlmostEqual(alpha_at([0.1, 0.2], [2.0, 4.0], 3), 0.15)
        self.assertIsNone(alpha_at([0.1, 0.2], [0.2, 0.4], 1))

    def test_classify_scales_translation_and_rotation(self):
        C = np.stack([unit(d) * (0.025 if AXIS[d[1:]] < 3 else 0.12) for d in DIRS])[:, None]
        C, scale = calibrate(C, DIRS, 0)
        m = np.stack([unit("+y") * 0.0125, unit("-ry") * 0.24, np.zeros(6)])
        labels, cos, eq, _ = classify(m, C, scale, DIRS, 0.25)
        self.assertEqual(labels.tolist(), ["+y", "-ry", "~none"])
        np.testing.assert_allclose(eq[:2], [0.125, 0.5], rtol=1e-6)

    def test_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "single_state.npz"
            write_fake(path)
            report, states = analyze(path, Path(tmp) / "out", plots=True)
            st = states[0]
            self.assertEqual(sorted(set(st["labels"].tolist())), ["+x", "-rz"])
            np.testing.assert_allclose(np.median(st["eq"][st["labels"] == "+x"]), 0.1, rtol=1e-2)
            self.assertTrue(np.all(st["hit"] == 1))
            # flat view: dz along one dim on all 50 rows, 50 * alpha per row -> 50 * alpha * sqrt(50) sigma
            np.testing.assert_allclose(st["views"]["flat"]["dist"][0], 50 * np.array([.02, .05, .1, .25, .5]) * np.sqrt(50))
            for name in ("02_pca2d_t000.png", "03_pca3d_t000.png", "04_behaviour_t010.png", "05_labels.png", "summary.md"):
                self.assertTrue((Path(tmp) / "out" / name).is_file(), name)


if __name__ == "__main__":
    unittest.main()
