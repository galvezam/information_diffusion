"""Temporal boundaries and independent futures are the core forecast contract."""
import unittest

import numpy as np
from scipy import sparse
import torch

from experiments.gnn.momentum import MomentumFeatures, MomentumModel, fit_momentum, rollout
from experiments.gnn.wave import forecast_metrics


class WaveTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.graph = sparse.csr_matrix([[0, 1, 0], [0, 0, 1], [0, 0, 0]])

    def test_history_windows_and_incoming_direction(self):
        features = MomentumFeatures(self.graph)
        history = np.array([9., 7., 10.])
        x, _, risk = features.build(history, 10, "Momentum GNN")
        np.testing.assert_array_equal(risk[0], [False, False, True])
        # Source 0 adopted at the exact start of the last-hour window.
        np.testing.assert_array_equal(x[0, :, 9], [0, 1, 0])
        np.testing.assert_array_equal(x[0, :, 10], [0, 1, 1])
        np.testing.assert_array_equal(x[0, 0, 8:14], 0)
        # A timestamp at h is a future label, never an observed feature.
        future = np.array([9., 7., 100.])
        np.testing.assert_array_equal(x, features.build(future, 10, "Momentum GNN")[0])

    def test_rate_control_uses_only_last_three_hours(self):
        features = MomentumFeatures(self.graph)
        # No recent activity: fixed persistence stays flat, unlike smoothed learned hazard.
        counts, trace = rollout(features, np.array([1., 2., 99.]), 10, 4, 3)
        np.testing.assert_array_equal(counts, np.full((3, 5), 2))
        self.assertTrue(np.isinf(trace[-1]))

    def test_future_changes_cannot_change_fitted_weights_or_forecast(self):
        graph = sparse.csr_matrix(np.ones((20, 20)) - np.eye(20))
        features = MomentumFeatures(graph)
        times = np.r_[np.arange(1., 17.), [np.inf] * 4]
        changed = np.where(times >= 12, 100., times)
        for name in ("Activity only", "Momentum GNN"):
            kwargs = dict(origin=12, name=name, start=6, validation_hours=2, checkpoints=(0, 2), seed=7)
            model, selected, _ = fit_momentum(features, times, **kwargs)
            other, selected_other, _ = fit_momentum(features, changed, **kwargs)
            self.assertEqual(selected, selected_other)
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, other.state_dict()[key], rtol=0, atol=0)
            first, trace = rollout(features, times, 12, 6, 4, model, seed=9)
            second, second_trace = rollout(features, changed, 12, 6, 4, other, seed=9)
            np.testing.assert_array_equal(first, second)
            np.testing.assert_array_equal(trace, second_trace)
            self.assertTrue(np.all(np.diff(first, axis=1) >= 0))
            self.assertTrue(np.all(first <= 20))
            np.testing.assert_array_equal(first[:, 0], (times < 12).sum())

    def test_zero_residual_matches_offset(self):
        model = MomentumModel("Activity only")
        x = torch.randn(8, 6)
        offset = torch.arange(8.) - 6
        torch.testing.assert_close(model(x, offset), offset)

    def test_simulation_recent_windows_use_new_synthetic_adoptions(self):
        features = MomentumFeatures(sparse.csr_matrix((30, 30)))
        original = features.build
        seen = []
        def record(history, hour, name):
            seen.append(history.copy())
            return original(history, hour, name)
        features.build = record
        model = MomentumModel("Activity only")
        history = np.r_[[9.5]*15, [np.inf]*15]
        counts, _ = rollout(features, history, 10, 3, 2, model, seed=2)
        self.assertGreater(counts[:, 1].sum(), counts[:, 0].sum())
        self.assertTrue(np.any(seen[1] == 10.5))
        self.assertTrue(np.isinf(history[15:]).all())

    def test_hourly_and_cumulative_metrics_are_distinct(self):
        scores = forecast_metrics({"test": np.array([[3, 5, 7]])}, np.array([3, 4, 7]), 10, [2]).iloc[0]
        self.assertAlmostEqual(scores.cumulative_rmse, np.sqrt(.5))
        self.assertAlmostEqual(scores.hourly_rmse, 1)
        self.assertEqual(scores.final_error, 0)


if __name__ == "__main__":
    unittest.main()
