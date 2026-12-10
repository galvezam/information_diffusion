"""Checks for exploratory fitting, calibration transforms, and ranking metrics."""
import unittest

import numpy as np
from scipy import sparse
import torch

from .investigate import CountFeatures, StandardizedModel, fit_standardized, ranking_metrics
from .models import Features
from .hazard import HazardModel

torch.set_num_threads(1)


class InvestigationTests(unittest.TestCase):
    def setUp(self):
        self.graph = sparse.csr_matrix(([1., 1., 1.], ([0, 1, 2], [2, 2, 3])), shape=(5,5))

    def test_counts_preserve_edge_direction(self):
        f = CountFeatures(self.graph)
        x = f.inputs([.5, .5, np.inf, np.inf, np.inf], 1, "GNN")[0]
        np.testing.assert_allclose(x[:,6], [0, 0, np.log(3), 0, 0])
        np.testing.assert_allclose(x[:,7], [0, 0, np.log(3), 0, 0])
        np.testing.assert_allclose(x[:,5], np.log(3))

    def test_scaling_is_fixed_and_constants_are_finite(self):
        model = StandardizedModel("MLP", torch.tensor([[0.,1.], [0.,3.]]), .1, linear=True)
        mean, scale = model.mean.clone(), model.scale.clone()
        self.assertTrue(torch.isfinite(model(torch.tensor([[50.,100.]]))).all())
        torch.testing.assert_close(model.mean, mean)
        torch.testing.assert_close(model.scale, scale)
        self.assertEqual(model.scale[0], 1)

    def test_fit_and_curve_selection_ignore_future(self):
        f = CountFeatures(self.graph)
        a = [.5, 2.5, 4.5, np.inf, np.inf]
        b = [.5, 2.5, 50., 100., 200.]
        for selection in ("bce", "curve"):
            m1, chosen1, _ = fit_standardized(f, a, "GNN", origin=4, start=0,
                validation_hours=1, checkpoints=(0,2), selection=selection)
            m2, chosen2, _ = fit_standardized(f, b, "GNN", origin=4, start=0,
                validation_hours=1, checkpoints=(0,2), selection=selection)
            self.assertEqual(chosen1, chosen2)
            for key, value in m1.state_dict().items():
                torch.testing.assert_close(value, m2.state_dict()[key], rtol=0, atol=0)

    def test_ranking_ties_and_perfect_predictions(self):
        tied = ranking_metrics([0, 1, 0, 1], [.2, .2, .2, .2])
        self.assertEqual(tied["auc"], .5)
        self.assertEqual(tied["average_precision"], .5)
        perfect = ranking_metrics([0,1,0,1], [.1,.9,.2,.8])
        self.assertEqual(perfect["auc"], 1)
        self.assertEqual(perfect["average_precision"], 1)

    def test_ranking_after_all_users_have_adopted(self):
        scores = ranking_metrics([], [])
        self.assertTrue(all(np.isnan(value) for value in scores.values()))

    def test_hazard_is_monotone_and_ignores_population_feedback(self):
        x = torch.zeros(3,10)
        x[:,6] = torch.tensor([0., .5, 1.])
        model = HazardModel("GNN", x, .01)
        p = torch.sigmoid(model(x))
        self.assertTrue(torch.all(p[1:] > p[:-1]))
        altered = x.clone()
        altered[:,4:6] = 1000
        torch.testing.assert_close(model(x), model(altered))
        self.assertTrue(torch.isfinite(model(x)).all())

    def test_hazard_fit_ignores_future(self):
        features = Features(self.graph)
        states = []
        for history in ([.5,2.5,4.5,np.inf,np.inf], [.5,2.5,40.,50.,60.]):
            model, _, _ = fit_standardized(features, history, "GNN", origin=4, start=0,
                validation_hours=1, checkpoints=(0,2), selection="curve", model_factory=HazardModel)
            states.append(model.state_dict())
        for key,value in states[0].items():
            torch.testing.assert_close(value,states[1][key],rtol=0,atol=0)


if __name__ == "__main__":
    unittest.main()
