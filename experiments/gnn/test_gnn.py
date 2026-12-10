"""Regression checks for direction, time boundaries, rollout, and leakage."""
import unittest

import numpy as np
from scipy import sparse
import torch

from diffusion.evaluation import evaluate_curves
from .models import Features, AdoptionModel, rollout
from .training import examples, fit
from .experiment import run_experiment


torch.set_num_threads(1)


class MicroscopicTests(unittest.TestCase):
    def setUp(self):
        self.graph = sparse.csr_matrix(([1., 1.], ([0, 1], [1, 2])), shape=(4, 4))
        self.features = Features(self.graph)

    def test_directed_incoming_mean_and_isolate(self):
        x = self.features.inputs([.5, np.inf, np.inf, np.inf], 1, "GNN")[0]
        np.testing.assert_array_equal(x[:, 6], [0, 1, 0, 0])
        np.testing.assert_array_equal(x[:, 7], [0, 1, 0, 0])
        np.testing.assert_array_equal(x[3, 6:], 0)
        self.assertEqual(x.shape, (4, 10))

    def test_labels_and_half_open_boundaries(self):
        history = np.array([.5, 1., 2., np.inf])
        x, y = examples(self.features, history, [1], "MLP")
        np.testing.assert_array_equal(y.numpy(), [1, 0, 0])
        np.testing.assert_array_equal(x[:, 0].numpy(), 0)
        changed = np.array([.5, 100., 200., np.inf])
        np.testing.assert_array_equal(self.features.inputs(history, 1, "GNN"),
                                      self.features.inputs(changed, 1, "GNN"))

    def test_fit_ignores_future_labels(self):
        a = np.array([.5, 2.5, 4.5, np.inf])
        b = np.array([.5, 2.5, 100., 101.])
        model_a, selected_a, _ = fit(self.features, a, "GNN", 0, 4, 1, (0, 2))
        model_b, selected_b, _ = fit(self.features, b, "GNN", 0, 4, 1, (0, 2))
        self.assertEqual(selected_a, selected_b)
        for key, value in model_a.state_dict().items():
            torch.testing.assert_close(value, model_b.state_dict()[key], rtol=0, atol=0)

    def test_rollout_ignores_future_and_preserves_counts(self):
        model = AdoptionModel("MLP", .3)
        a, times = rollout(model, self.features, [.5, 2., 3., np.inf], 1, 5, runs=8)
        b, _ = rollout(model, self.features, [.5, 90., np.inf, 5.], 1, 5, runs=8)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a[:, 0], 1)
        self.assertTrue((np.diff(a, axis=1) >= 0).all())
        self.assertTrue((a <= 4).all())
        for index, boundary in enumerate(range(1, 6)):
            np.testing.assert_array_equal(a[:, index], (times < boundary).sum(1))

    def test_synchronous_neighbor_updates(self):
        class DeterministicExposure(AdoptionModel):
            def forward(self, x):
                return torch.where(x[..., 6] > 0, 100., -100.)
        model = DeterministicExposure("GNN", .1)
        counts, _ = rollout(model, self.features, [.5, np.inf, np.inf, np.inf], 1, 4, 2)
        np.testing.assert_array_equal(counts, [[1, 2, 3, 3], [1, 2, 3, 3]])

    def test_shuffling_changes_messages_not_own_features(self):
        history = [.5, 1.5, np.inf, np.inf]
        actual = self.features.inputs(history, 2, "GNN")
        shuffled = self.features.inputs(history, 2, "GNN shuffled")
        np.testing.assert_array_equal(actual[:, :, :6], shuffled[:, :, :6])
        self.assertFalse(np.array_equal(actual[:, :, 6:], shuffled[:, :, 6:]))
        a = sum(p.numel() for p in AdoptionModel("GNN", .1).parameters())
        b = sum(p.numel() for p in AdoptionModel("GNN shuffled", .1).parameters())
        self.assertEqual(a, b)

    def test_metric_scores_mean_curve_and_excludes_origin(self):
        scores = evaluate_curves({"test": np.array([[0, 0, 2], [0, 2, 4]])},
                                 np.array([99, 2, 5]), np.array([1, 2, 3]), 1)
        self.assertAlmostEqual(scores.test_rmse.iloc[0], np.sqrt(2.5))
        self.assertEqual(scores.final_error.iloc[0], -2)

    def test_full_small_experiment(self):
        result = run_experiment(self.graph, [.5, 2.5, 4.5, np.inf], start=0,
            origin=4, end=7, runs=2, fit_runs=1, seeds=(42,), validation_hours=1,
            checkpoints=(0, 2))
        self.assertEqual(len(result["aggregate_metrics"]), 6)
        self.assertEqual(len(result["gains"]), 1)
        for curves in result["predictions"].values():
            self.assertEqual(curves.shape, (2, 4))
            np.testing.assert_array_equal(curves[:, 0], 2)
        self.assertTrue(np.isfinite(result["aggregate_metrics"].test_rmse).all())


if __name__ == "__main__":
    unittest.main()
