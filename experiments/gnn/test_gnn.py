"""Small checks for direction, boundary labels, temporal leakage, and rollouts."""
import unittest
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
from scipy import sparse
import torch

from experiments.gnn.experiment import run_experiment
from experiments.gnn.models import AdoptionModel, Features, ensemble, transition
from experiments.gnn.training import classification_metrics, one_step
from experiments.gnn.artifacts import load_heuristic_reference


class GNNTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.graph = sparse.csr_matrix([[0, 1, 0], [0, 0, 1], [0, 0, 0]])

    def test_incoming_messages_and_isolated_nodes(self):
        features = Features(self.graph)
        active = np.array([1, 0, 0])
        x = features.inputs(active, 24, "GNN")[0]
        np.testing.assert_array_equal(x[:, 4], [0, 1, 0])
        np.testing.assert_allclose(x[:, 4:], features.incoming @ x[:, :4])
        np.testing.assert_array_equal(x[0, 4:], 0)
        self.assertTrue(np.isfinite(x).all())

    def test_strict_boundaries_and_risk_mask(self):
        active, risk, label = transition(np.array([23.99, 24, 24.99, 25, np.inf]), 24)
        np.testing.assert_array_equal(active, [1, 0, 0, 0, 0])
        np.testing.assert_array_equal(label, [0, 1, 1, 0, 0])
        self.assertFalse(np.any(label & ~risk))

    def test_rollout_is_progressive_reproducible_and_synchronous(self):
        features = Features(self.graph)
        model = AdoptionModel("Exposure logistic", .5)
        with torch.no_grad():
            model.network.weight.zero_()
            model.network.weight[0, 4] = 200
            model.network.bias.fill_(-100)
        seeds = np.array([True, False, False])
        draws = ensemble(model, features, seeds, end_hour=27, runs=3, seed=10)
        np.testing.assert_array_equal(draws, np.tile([1, 2, 3, 3], (3, 1)))
        np.testing.assert_array_equal(draws, ensemble(model, features, seeds, 27, 3, 10))
        np.testing.assert_array_equal(seeds, [True, False, False])

    def test_future_labels_do_not_change_fitting_or_rollouts(self):
        graph = sparse.csr_matrix(np.ones((12, 12)) - np.eye(12))
        labels = np.array([0, 1.1, 1.8, 2.1, 2.8, 3.1, 3.8, 4.1, 4.8, 5.1, 6.1, np.inf])
        changed = labels.copy()
        changed[labels >= 5] = [6.8, 6.9, np.inf]
        kwargs = dict(seed_hour=1, train_end=3, validation_end=4, fit_end=5,
                      end_hour=7, runs=3, random_seed=3, epochs=2)
        first = run_experiment(graph, labels, **kwargs)
        second = run_experiment(graph, changed, **kwargs)
        self.assertTrue(first['best'].equals(second['best']))
        for name in first['models']:
            np.testing.assert_array_equal(first['predictions'][name], second['predictions'][name])
            for key, value in first['models'][name].state_dict().items():
                torch.testing.assert_close(value, second['models'][name].state_dict()[key], rtol=0, atol=0)
        self.assertFalse(np.array_equal(first['observed'], second['observed']))
        self.assertTrue((first['best'].calibration_nll_after <= first['best'].calibration_nll_before + 1e-8).all())

    def test_tied_probability_metrics(self):
        metrics, _ = classification_metrics([0, 1, 0, 1], [.2] * 4)
        self.assertAlmostEqual(metrics['roc_auc'], .5)
        self.assertAlmostEqual(metrics['average_precision'], .5)
        metrics, _ = classification_metrics([0, 1], [.1, .9])
        self.assertEqual(metrics['average_precision'], 1)
        self.assertEqual(metrics['roc_auc'], 1)

    def test_within_hour_auc_excludes_hours_without_both_classes(self):
        model = AdoptionModel("Logistic", .1)
        with torch.no_grad():
            model.network.weight[0, 3] = 5
        scores, _, _, hourly = one_step(model, Features(self.graph),
                                        np.array([24.5, np.inf, np.inf]), [24, 25])
        self.assertEqual(scores["evaluable_hours"], 1)
        self.assertEqual(scores["mean_within_hour_auc"], .5)
        self.assertTrue(np.isnan(hourly.within_hour_auc.iloc[1]))
        self.assertLess(scores["roc_auc"], .5)

    def test_invalid_splits(self):
        with self.assertRaises(ValueError):
            run_experiment(self.graph, [0, 1, np.inf], train_end=72)

    def test_benchmark_rejects_mismatched_protocol_and_inputs(self):
        root = Path(__file__).resolve().parents[2]
        folder = root / "experiments/heuristic/benchmark"
        reference = json.loads((folder / "manifest.json").read_text())
        import pandas as pd
        curves = pd.read_csv(folder / "curves.csv")
        result = dict(hours=curves.hour.to_numpy(), observed=curves.observed.to_numpy())
        load_heuristic_reference(root, reference, result)
        for kind in ("config", "input_sha256", "source_sha256", "graph"):
            bad = deepcopy(reference)
            key = next(iter(bad[kind]))
            bad[kind][key] = "changed"
            with self.assertRaises(ValueError):
                load_heuristic_reference(root, bad, result)
        with self.assertRaises(ValueError):
            load_heuristic_reference(root, reference, dict(result, observed=result["observed"] + 1))


if __name__ == '__main__':
    unittest.main()
