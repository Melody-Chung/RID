"""row_profile on a fake flow policy with a known answer: a[h,d] = mu[h,d] + sigma[h,d] * z[h,d].

Then gain == sigma exactly (H1), and the noise that realises an action offset is
offset * a_int / sigma (H2), so the analysis must recover both with R² ~ 1 and beat the
constant-over-rows prediction whenever sigma varies over rows.
"""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from rid.action_execution import ACTION_EXECUTION
from rid.recording import Store
from experiments.noise_action_map.row_profile.analyze import analyze
from experiments.noise_action_map.row_profile.collect import push_batch, responses

H, D, S = 20, 32, 6
EPS = [0.25, 1.0, 3.0]
ROWS = [0, 5, 19]
A_INT = np.array([2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 1.0], np.float32)


def fake_policy(sigma, mu):
    def decode(z):
        out = np.zeros_like(z)
        out[..., :7] = mu + sigma * z[..., :7]
        return out
    return decode


def make_sigma(rng):
    rows = np.linspace(0.3, 1.0, H)[:, None]          # small on executed rows, as hypothesised
    return (rows * rng.uniform(.8, 1.2, (1, 7))).astype(np.float32)


class RowProfileTests(unittest.TestCase):
    def test_push_batch_and_central_differences_recover_the_jacobian(self):
        rng = np.random.default_rng(0)
        sigma, mu = make_sigma(rng), rng.standard_normal((H, 7)).astype(np.float32)
        z = rng.standard_normal((H, D)).astype(np.float32)
        col, row = responses(fake_policy(sigma, mu)(push_batch(z, EPS, ROWS, 1.0)), EPS, ROWS, 1.0)
        self.assertEqual(col.shape, (3, 7, H, 7))
        self.assertEqual(row.shape, (3, 7, H, 7))
        np.testing.assert_allclose(col[1, 2, :, 2], sigma[:, 2], rtol=1e-4)
        np.testing.assert_allclose(col[1, 2, :, 0], 0, atol=1e-5)        # no cross-dim coupling
        np.testing.assert_allclose(row[1, 4, 5, 4], sigma[5, 4], rtol=1e-4)
        np.testing.assert_allclose(np.delete(row[1, 4, :, 4], 5), 0, atol=1e-5)  # only the pushed row

    def test_analysis_recovers_gain_equals_spread_and_template_profile(self):
        rng = np.random.default_rng(1)
        gain_rec = {k: [] for k in ("episode_seed", "t", "hand", "z_base", "base_internal", "sigma", "mean",
                                    "samples", "col_resp", "row_resp", "a_int")}
        probe = Store()
        method = "inv:flowdagger"
        for si in range(S):
            seed, t = si // 2, 10 * (si % 2)
            sigma, mu = make_sigma(rng), rng.uniform(-.2, .2, (H, 7)).astype(np.float32)
            decode = fake_policy(sigma, mu)
            z = rng.standard_normal((H, D)).astype(np.float32)
            samples = decode(rng.standard_normal((4000, H, D)).astype(np.float32))[..., :7]
            col, row = responses(decode(push_batch(z, EPS, ROWS, 1.0)), EPS, ROWS, 1.0)
            hand = rng.standard_normal(3)
            for key, value in dict(episode_seed=seed, t=t, hand=hand, z_base=z, base_internal=decode(z)[:, :7],
                                   sigma=samples.std(0), mean=samples.mean(0), samples=samples[:8],
                                   col_resp=col, row_resp=row, a_int=A_INT).items():
                gain_rec[key].append(value)
            base_env = rng.uniform(-.3, .3, (H, 7)).astype(np.float32)
            j = probe.state(episode_seed=seed, t=t, hand=hand, z_base=z, base_env=base_env)
            probe.case(state_idx=j, editor=method, direction="none", alpha=0.0, z=z,
                       ref=base_env, actions=base_env)
            for direction, d in (("+x", 0), ("-z", 2), ("+rx", 3)):
                sign = 1.0 if direction[0] == "+" else -1.0
                ref = base_env.copy()
                ref[:, d] += sign * .25
                dz = np.zeros_like(z)
                dz[:, d] = sign * .25 * A_INT[d] / sigma[:, d]   # exact inverse of the fake policy
                probe.case(state_idx=j, editor=method, direction=direction, alpha=.25, z=z + dz,
                           ref=ref, actions=ref)
        meta = dict(task="toy", H=H, eps=EPS, rows=ROWS, row_eps=1.0, args=dict(samples=4000),
                    action_execution=ACTION_EXECUTION)
        with tempfile.TemporaryDirectory() as tmp:
            gain_path, probe_path = Path(tmp) / "gain.npz", Path(tmp) / "probe.npz"
            np.savez(gain_path, meta_json=np.asarray(json.dumps(meta)),
                     **{k: np.asarray(v) for k, v in gain_rec.items()})
            probe.save(str(probe_path), dict(action_execution=ACTION_EXECUTION))
            report = analyze(gain_path, Path(tmp) / "out", probe=probe_path, method=method,
                             exec_rows=5, plots=False)
            h1 = {r["dim"]: r for r in report["h1"]}
            self.assertGreater(h1["x"]["corr_over_rows"], .99)
            self.assertAlmostEqual(h1["x"]["loglog_slope"], 1.0, places=1)
            self.assertAlmostEqual(h1["x"]["gain_over_sigma_median"], 1.0, places=1)
            self.assertGreater(h1["x"]["need_early_late"], 1.5)
            self.assertEqual(report["matched_states"], S)
            h2 = {r["dim"]: r for r in report["h2"]}
            self.assertEqual(set(h2), {"x", "z", "rx"})
            self.assertGreater(h2["x"]["r2_gain_zero_param"], .99)
            self.assertAlmostEqual(h2["x"]["slope_gain"], 1.0, places=2)
            self.assertGreater(h2["rx"]["r2_sigma_one_param"], .99)
            self.assertLess(h2["x"]["r2_constant_one_param"], h2["x"]["r2_gain_zero_param"] - .05)
            self.assertGreater(h2["z"]["dz_early_late"], 1.5)
            loc = {r["row"]: r for r in report["locality"]}
            self.assertGreater(loc[5]["share_on_row"], .99)
            self.assertAlmostEqual(report["cross_gain_relative"][0][1], 0.0, places=4)
            self.assertTrue((Path(tmp) / "out" / "summary.md").is_file())


if __name__ == "__main__":
    unittest.main()
