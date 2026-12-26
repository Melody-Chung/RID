"""Synthetic checks for the 7-DOF directions and the direction_templates, direction_templates (composites), template_transfer, chunk_horizon analyses.

The fake "inversion" maps an action change linearly into noise
(dz[:, :7] = 0.5 * (ref - base)), so additivity, separability and segment
locality are known in advance.
"""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from rid.action_execution import ACTION_EXECUTION
from rid.directions import SEVEN_DOF, action_vector, edit_env_chunk, elements, segment_rows
from rid.metrics import motion_metrics, relative_rotation
from rid.noise_transfer import SHUFFLE, shuffle_map
from rid.recording import Store

H, K = 12, 12
METHOD = "inv:flowdagger"


def fake_motion(ref, base, k):
    """Per-step position offsets: integrate 1 cm per unit action change on xyz."""
    return np.cumsum(0.01 * (ref - base)[:k, :3], axis=0)


def write_probe(path, directions, seg=4, states=6):
    rng = np.random.default_rng(1)
    store = Store()
    for si in range(states):
        z = rng.standard_normal((H, 32)).astype(np.float32)
        base = rng.uniform(-0.3, 0.3, (H, 7)).astype(np.float32)
        base[:, 6] = -1.0
        base_traj = np.zeros((K, 8), np.float32)
        base_traj[:, 6] = 1.0   # quat w
        store.state(episode_seed=si // 2, t=si, z_base=z, base_env=base, base_traj=base_traj)
        offset = 0.3 * rng.standard_normal((H, 32)).astype(np.float32)   # inversion's own offset
        for editor in ("direct", METHOD):
            for d in (["none"] if editor != "direct" else []) + directions:
                ref, _ = edit_env_chunk(base, d, 0.25, "offset", seg)
                actions = ref + 1e-3 * rng.standard_normal(ref.shape).astype(np.float32)
                noise = np.full_like(z, np.nan)
                if editor != "direct":
                    noise = z + offset
                    noise[:, :7] += 0.5 * (ref - base) + 1e-3 * rng.standard_normal((H, 7))
                e = fake_motion(ref, base, K)
                traj = base_traj.copy()
                traj[:, :3] += e
                v = action_vector(d.split(">")[0]) if d != "none" else np.zeros(7)
                rot = 0.01 * v[3:6]
                grip = -0.01 * v[6]
                store.case(state_idx=si, editor=editor, direction=d, alpha=0.25, z=noise, ref=ref,
                           actions=actions, recon_mse=np.nan if editor == "direct" else float(np.mean((actions - ref) ** 2)),
                           clip_frac=0.0, latency_ms=1.0, disp=e[-1], rot_disp=rot, grip_disp=grip, traj=traj,
                           grip_change=0.0)
    meta = dict(task="toy", editors=["direct", METHOD], directions=directions, alphas=[0.25],
                exec_steps=K, advance_steps=4, H=H, args=dict(segment_steps=seg), env_dim=7,
                action_execution=ACTION_EXECUTION)
    store.save(str(path), meta)


class DirectionTests(unittest.TestCase):
    def test_composite_is_sum_of_elements(self):
        np.testing.assert_array_equal(action_vector("+x+z"), action_vector("+x") + action_vector("+z"))
        self.assertEqual(elements("+x-rz"), ["+x", "-rz"])

    def test_rotation_and_gripper_edits_touch_only_their_dims(self):
        base = np.zeros((4, 7), np.float32)
        ref, _ = edit_env_chunk(base, "-ry", 0.5)
        np.testing.assert_array_equal(ref[:, 4], -0.5)
        self.assertEqual(np.count_nonzero(ref), 4)
        ref, _ = edit_env_chunk(base - 1, "+g", 0.5)
        np.testing.assert_array_equal(ref[:, 6], 1.0)
        np.testing.assert_array_equal(ref[:, :6], -1.0)

    def test_segmented_edit(self):
        base = np.zeros((10, 7), np.float32)
        ref, _ = edit_env_chunk(base, "+x>+z", 0.25, segment_steps=3)
        np.testing.assert_array_equal(ref[:3, 0], 0.25)
        np.testing.assert_array_equal(ref[3:, 0], 0.0)
        np.testing.assert_array_equal(ref[3:, 2], 0.25)
        self.assertEqual(segment_rows("+x>+z", 10, 3), [("+x", 0, 3), ("+z", 3, 10)])

    def test_motion_metrics_7dof(self):
        self.assertEqual(motion_metrics("+rz", np.zeros(3), np.array([0, 0, .05]), 0.0)["hit"], 1.0)
        self.assertEqual(motion_metrics("+rz", np.zeros(3), np.array([0, 0, -.05]), 0.0)["hit"], 0.0)
        self.assertEqual(motion_metrics("+g", np.zeros(3), np.zeros(3), -0.01)["hit"], 1.0)
        self.assertEqual(motion_metrics("-g", np.zeros(3), np.zeros(3), -0.01)["hit"], 0.0)
        self.assertEqual(motion_metrics("+x+z", np.array([.01, 0, .01]), np.zeros(3), 0.0)["hit"], 1.0)
        q = np.array([0, 0, np.sin(.05), np.cos(.05)])
        np.testing.assert_allclose(relative_rotation(q, [0, 0, 0, 1]), [0, 0, .1], atol=1e-9)

    def test_shuffle_map_matches_canonical_and_covers_7dof(self):
        self.assertEqual(shuffle_map(list(SHUFFLE)), SHUFFLE)
        m = shuffle_map(list(SEVEN_DOF))
        self.assertTrue(all(k != v for k, v in m.items()))
        self.assertEqual(sorted(m.values()), sorted(SEVEN_DOF))


class AnalysisTests(unittest.TestCase):
    def test_elements_separates_seven_dof_directions(self):
        from experiments.noise_action_map.direction_templates.analyze_elements import analyze
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "probe.npz"
            write_probe(probe, list(SEVEN_DOF))
            r = analyze(probe, Path(tmp) / "out")["methods"][METHOD]
            self.assertGreater(r["loo_episode_accuracy"], 0.6)
            self.assertGreater(r["same_dir_cos"], 0.9)
            heat = np.array(r["mean_dz_per_dim"])
            # +rx row should load on noise dim 3
            self.assertEqual(int(np.argmax(np.abs(heat[r["directions"].index("+rx")]))), 3)
            noop = {x["direction"]: x["noop_edit"] for x in analyze(probe, Path(tmp) / "o2")["control"]
                    if x["editor"] == METHOD}
            self.assertEqual(noop["-g"], 1.0)   # base gripper already open

    def test_elements_projection_xyz_only(self):
        from experiments.noise_action_map.direction_templates.project_elements import analyze
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "probe.npz"
            write_probe(probe, list(SEVEN_DOF))
            r = analyze(probe, Path(tmp) / "out", directions="translation")
            self.assertEqual(r["directions"], ["+x", "-x", "+y", "-y", "+z", "-z"])
            self.assertEqual(r["target_dims"], [0, 1, 2])
            for name in ("proj_axes", "proj_readout"):
                self.assertEqual(r[name]["direction_accuracy"], 1.0)
            r = analyze(probe, Path(tmp) / "all", directions="all")
            self.assertEqual(r["proj_axes"]["direction_accuracy"], 1.0)   # scored on xyz cases only

    def test_composites_composites_are_additive(self):
        from experiments.noise_action_map.direction_templates.analyze_composites import analyze
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "probe.npz"
            write_probe(probe, ["+x", "+y", "+z", "+x+z", "+y+z"])
            rows = analyze(probe, Path(tmp) / "out")["methods"][METHOD]["per_composite"]
            for r in rows:
                self.assertGreater(r["cos_sum"], 0.99)
                self.assertLess(r["cos_control"], 0.8)
                np.testing.assert_allclose(r["weights"], [1, 1], atol=0.05)

    def test_composites_projection_3d(self):
        from experiments.noise_action_map.direction_templates.project_composites import analyze
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "probe.npz"
            write_probe(probe, ["+x", "+y", "+z", "+g", "+x+z", "+z+g"])
            rows = {r["composite"]: r for r in analyze(probe, Path(tmp) / "out")["rows"]}
            self.assertGreater(rows["+x+z"]["axes"]["cos"], 0.99)
            self.assertGreater(rows["+x+z"]["axes"]["kept"], 0.95)
            self.assertLess(rows["+z+g"]["axes"]["kept"], 0.7)     # gripper part is outside x/y/z
            self.assertTrue((Path(tmp) / "out" / "02_parallelograms.png").is_file())

    def test_chunk_horizon_segments_and_k_curves(self):
        from experiments.noise_action_map.chunk_horizon.analyze import analyze
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "probe.npz"
            write_probe(probe, ["+x", "-x", "+z", "-z", "+x>+z"])
            evals = []
            for k in (1, 5):
                d = Path(tmp) / f"eval_k{k}"
                d.mkdir()
                (d / "eval.json").write_text(json.dumps(dict(exec_steps=k, tasks=[dict(
                    task_id=0, success_rate=0.5, episodes=[dict(steps=100, success=True)])])))
                evals.append(d)
            r = analyze(probe, Path(tmp) / "out", ks=(1, 2, 4, 12), evals=evals)
            segs = {(x["editor"], x["segment"]): x for x in r["part_5a"]}
            for editor in ("direct", METHOD):
                self.assertGreater(segs[(editor, 0)]["action_cos_own"], 0.9)
                self.assertLess(segs[(editor, 0)]["action_cos_other"], 0.1)
                self.assertGreater(segs[(editor, 1)]["robot_hit"], 0.9)
            self.assertGreater(segs[(METHOD, 1)]["noise_cos_own"], 0.9)
            self.assertEqual(sorted({x["k"] for x in r["part_5c"]}), [1, 2, 4, 12])
            self.assertEqual(len(r["eval"]), 2)
            self.assertTrue((Path(tmp) / "out" / "summary.md").is_file())


class TransferReportTests(unittest.TestCase):
    def test_transfer_report_handles_rotation_and_gripper(self):
        from rid.analyze_transfer import analyze
        rng = np.random.default_rng(0)
        dirs = ["+x", "-x", "+rz", "+g"]
        store = Store()
        for si in range(4):
            base = rng.uniform(-.3, .3, (H, 7)).astype(np.float32)
            store.state(episode_seed=10 + si // 2, init_index=si, t=0, base_env=base)
            for d in dirs:
                ref, _ = edit_env_chunk(base, d, .25)
                v = action_vector(d)
                for editor in ("baseline", "direct", "transfer", "shuffled", "random"):
                    good = editor in ("direct", "transfer")
                    actions = ref if good else base
                    store.case(state_idx=si, editor=editor, direction=d, applied_direction=d, alpha=.25,
                               z=np.zeros((H, 32), np.float32), noise_delta=np.zeros((H, 32), np.float32),
                               actions=actions, ref=ref, disp=(0.01 * v[:3] if good else np.zeros(3)),
                               rot_disp=(0.05 * v[3:6] if good else np.zeros(3)),
                               grip_disp=(-0.01 * v[6] if good else 0.0),
                               recon_mse=float(np.mean((actions - ref) ** 2)), clip_frac=0.0, grip_change=0.0)
        meta = dict(action_execution=ACTION_EXECUTION, target_state_inversions=0, same_task=False,
                    blocked_train_init_indices=[], completed=True, alphas=[.25], directions=dirs,
                    exec_steps=5, H=H, n_states=4, editors=["baseline", "direct", "transfer", "shuffled", "random"],
                    args=dict(method=METHOD), training=dict(source_method=METHOD, source="s.npz", source_sha256="x", reference="r", aggregation="a"), task="toy",
                    elapsed_s=1.0, test_episode_seeds=[10, 11])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "transfer.npz"
            store.save(str(path), meta)
            report = analyze(path, plots=False)
            by = {(r["editor"], r["direction"]): r for r in report["by_direction"]}
            self.assertEqual(by[("transfer", "+rz")]["hit_rate"], 1.0)
            self.assertEqual(by[("transfer", "+g")]["hit_rate"], 1.0)
            self.assertGreater(by[("transfer", "+rz")]["action_align_cos"], 0.99)
            self.assertEqual(by[("random", "+x")]["hit_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
