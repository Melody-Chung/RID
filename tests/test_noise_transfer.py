import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from rid.analyze_transfer import cluster_interval
from rid.action_execution import ACTION_EXECUTION, libero_action, require_current_execution
from rid.directions import CANONICAL, direction_vector
from rid.noise_transfer import candidates, fit_templates, new_episode_seeds
from rid.transfer import forbid_inversion


def write_training(path, missing_control=False):
    states, editors, directions, alphas, noises = [], [], [], [], []
    for si in range(2):
        baseline = np.full((2, 3), 100 * (si + 1), np.float32)
        for name in ["none", *CANONICAL]:
            if missing_control and si == 1 and name == "none":
                continue
            states.append(si)
            editors.append("inv:flowdagger")
            directions.append(name)
            alphas.append(0 if name == "none" else .5)
            noises.append(baseline if name == "none" else baseline + (si + 1) * direction_vector(name))
    order = np.random.default_rng(10).permutation(len(states))
    meta = dict(env_dim=7, action_execution=ACTION_EXECUTION,
                editors=["inv:flowdagger"], args=dict(edit_mode="offset"))
    np.savez(path, s_episode_seed=np.array([0, 1]), s_z_base=np.zeros((2, 2, 3)),
             c_state_idx=np.asarray(states)[order], c_editor=np.asarray(editors)[order],
             c_direction=np.asarray(directions)[order], c_alpha=np.asarray(alphas)[order],
             c_z=np.asarray(noises)[order], meta_json=np.asarray(json.dumps(meta)))


class TransferTests(unittest.TestCase):
    def test_gripper_matches_openpi_example_without_sign_conversion(self):
        for gripper in [-1., 0., 1.]:
            action = np.array([0., 0., 0., 0., 0., 0., gripper], np.float32)
            np.testing.assert_array_equal(libero_action(action), action)

    def test_old_probes_are_rejected_instead_of_mixing_execution_conventions(self):
        with self.assertRaisesRegex(ValueError, "legacy"):
            require_current_execution({})

    def test_templates_cancel_state_specific_inversion_bias(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "probe.npz"
            write_training(source)
            keys, templates, info = fit_templates(source)
            for key, template in zip(keys, templates):
                expected = np.broadcast_to(1.5 * direction_vector(key[0]), (2, 3))
                np.testing.assert_array_equal(template, expected)
            self.assertEqual(info["train_episode_seeds"], [0, 1])
            self.assertEqual(info["template_counts"], [2] * 6)

    def test_missing_none_control_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "probe.npz"
            write_training(source, missing_control=True)
            with self.assertRaisesRegex(ValueError, "Missing none"):
                fit_templates(source)

    def test_different_seed_cannot_reuse_training_initial_state(self):
        # Seeds 4 and 5 wrap back to training init indices 0 and 1.
        self.assertEqual(new_episode_seeds([0, 1], 4, 2, seed_start=4), [6, 7])
        with self.assertRaisesRegex(ValueError, "Only 2 unseen"):
            new_episode_seeds([0, 1], 4, 3)

    def test_new_task_can_use_its_own_initial_states(self):
        self.assertEqual(new_episode_seeds([0, 1], 4, 2, seed_start=4, same_task=False), [4, 5])

    def test_candidates_use_frozen_templates_without_inversion(self):
        class ForwardOnly:
            def denoise(self, ctx, z):
                self.seen = z.copy()
                return z

            def to_env(self, z, state):
                actions = np.zeros((len(z), 7), np.float32)
                actions[:, :3] = z
                actions[:, -1] = .5
                return actions

            invert = staticmethod(forbid_inversion)

        backend = ForwardOnly()
        keys = [(name, .5) for name in CANONICAL]
        templates = np.stack([np.broadcast_to(direction_vector(name), (2, 3)) for name in CANONICAL])
        z = np.zeros((2, 3), np.float32)
        actions = np.zeros((2, 7), np.float32)
        actions[:, -1] = .5
        results = candidates(backend, SimpleNamespace(state=np.zeros(8)), z, actions, keys, templates, [123, 13, 0])
        self.assertEqual(len(results), 36)
        self.assertEqual(backend.seen.shape, (24, 2, 3))
        positive_x = [r for r in results if r["direction"] == "+x"]
        correct = next(r for r in positive_x if r["editor"] == "transfer")
        wrong = next(r for r in positive_x if r["editor"] == "shuffled")
        random = next(r for r in positive_x if r["editor"] == "random")
        np.testing.assert_array_equal(correct["z"], templates[0])
        np.testing.assert_array_equal(wrong["z"], templates[2])
        self.assertAlmostEqual(float(np.linalg.norm(random["noise_delta"])), float(np.linalg.norm(templates[0])), places=5)
        naive = next(r for r in positive_x if r["editor"] == "naive")
        self.assertEqual(naive["applied_direction"], "+x")
        np.testing.assert_allclose(naive["noise_delta"][:, 1:], 0)
        self.assertTrue((naive["noise_delta"][:, 0] > 0).all())
        self.assertAlmostEqual(float(np.linalg.norm(naive["noise_delta"])), float(np.linalg.norm(templates[0])), places=5)
        np.testing.assert_array_equal(z, np.zeros((2, 3)))
        with self.assertRaisesRegex(RuntimeError, "forbidden"):
            backend.invert(None, None)

    def test_confidence_intervals_require_multiple_episodes(self):
        self.assertIsNone(cluster_interval(np.ones(12), np.zeros(12)))
        self.assertEqual(cluster_interval(np.ones(12), np.repeat([0, 1], 6)), [1., 1.])


if __name__ == "__main__":
    unittest.main()
