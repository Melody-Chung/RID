import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from rid.directions import CANONICAL, direction_vector
from rid.editors import PAPER_EDITORS, build_editors
from rid.recording import Store
from experiments.noise_action_map.flow_inversion.analyze import part_1a, part_1b, part_1c

H, D, STEPS = 6, 7, 3
# Per-method action error scale, so the expected ranking is known.
ERROR = {"inv:frs": 1e-1, "inv:flowdagger": 1e-3, "inv:unisteer": 1e-4}


def write_probe(path):
    rng = np.random.default_rng(0)
    store = Store()
    for si in range(4):
        seed = si // 2
        z = rng.standard_normal((H, 32)).astype(np.float32)
        base = rng.uniform(-0.5, 0.5, (H, D)).astype(np.float32)
        store.state(episode_seed=seed, t=si, z_base=z, base_env=base)
        for editor in PAPER_EDITORS:
            z_rt = z + ERROR[editor] * rng.standard_normal(z.shape).astype(np.float32)
            store.roundtrip(state_idx=si, editor=editor, method="x", z_rt=z_rt,
                            z_mse=float(np.mean((z_rt - z) ** 2)), z_mse_act=0.0, z_mse_pad=0.0,
                            z_cos=1.0, action_mse=ERROR[editor] ** 2, latency_ms=1.0)
        for editor in ("direct",) + PAPER_EDITORS:
            for direction in (["none"] if editor != "direct" else []) + list(CANONICAL):
                ref = base.copy()
                disp = np.zeros(3)
                if direction != "none":
                    ref[:, :3] += 0.25 * direction_vector(direction)
                    disp = 0.01 * direction_vector(direction)
                noise = 0 if editor == "direct" else ERROR[editor]
                actions = ref + noise * rng.standard_normal(ref.shape).astype(np.float32)
                store.case(state_idx=si, editor=editor, direction=direction, alpha=0.25,
                           actions=actions, ref=ref, recon_mse=float(np.mean((actions - ref) ** 2)),
                           latency_ms=1.0, disp=disp)
    meta = dict(task="toy", editors=["direct", *PAPER_EDITORS], exec_steps=STEPS, H=H)
    store.save(str(path), meta)


class FlowInversion1AnalysisTests(unittest.TestCase):
    def test_1a_ranks_methods_by_reconstruction_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "probe.npz"
            write_probe(probe)
            report = part_1a(probe, Path(tmp) / "a")
            edited = {r["editor"]: r for r in report["rows"] if r["subset"].startswith("edited")}
            self.assertLess(edited["inv:unisteer"]["mse_full"], edited["inv:flowdagger"]["mse_full"])
            self.assertLess(edited["inv:flowdagger"]["mse_full"], edited["inv:frs"]["mse_full"])
            self.assertEqual(edited["inv:frs"]["hit_rate"], 1.0)
            self.assertAlmostEqual(edited["inv:frs"]["relative_to_direct"], 1.0)
            self.assertTrue((Path(tmp) / "a" / "summary.md").is_file())

    def test_1b_reports_noise_roundtrip_per_method(self):
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "probe.npz"
            write_probe(probe)
            report = part_1b(probe, Path(tmp) / "b")
            rows = {r["editor"]: r for r in report["rows"]}
            self.assertEqual(set(rows), set(PAPER_EDITORS))
            self.assertLess(rows["inv:unisteer"]["z_mse"], rows["inv:frs"]["z_mse"])

    def test_1c_collects_transfer_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = []
            for method in ("frs", "unisteer"):
                run = Path(tmp) / f"1c_{method}"
                run.mkdir()
                (run / "protocol.json").write_text(json.dumps({"args": {"method": f"inv:{method}"}}))
                (run / "report.json").write_text(json.dumps({"metrics": [dict(
                    editor="transfer", alpha=0.25, n=6, hit_rate=0.5, projection_cm=0.1,
                    relative_to_direct=0.4)]}))
                runs.append(run)
            part_1c(runs, Path(tmp) / "c")
            rows = json.loads((Path(tmp) / "c" / "transfer.json").read_text())["rows"]
            self.assertEqual([r["source_method"] for r in rows], ["inv:frs", "inv:unisteer"])

    def test_paper_presets(self):
        editors = {e.name: e for e in build_editors(",".join(PAPER_EDITORS), "offset", "keep_base")}
        self.assertEqual(editors["inv:frs"].method, "euler_reverse")
        self.assertEqual(editors["inv:frs"].pad_noise, "resample")
        self.assertEqual(editors["inv:flowdagger"].method, "perstep_fp")
        self.assertEqual(editors["inv:unisteer"].method, "fixed_point")
        self.assertTrue(all(e.pad_mode == "zero" for e in editors.values()))


if __name__ == "__main__":
    unittest.main()
