"""Protocol C regression tests for selection, weighting and grouping."""
import unittest
from types import SimpleNamespace

import numpy as np
from scipy.stats import wasserstein_distance

from experiments.cascade_evaluation import (candidate_mask, half_time, holdout,
                                            positive_weight, replicate_sizes, run_model, score)


def cascade(root, size):
    return SimpleNamespace(root=root, size=size, times=np.arange(size),
                           duration=size - 1, adoption_curve=lambda: np.ones(21))


class CascadeTests(unittest.TestCase):
    def test_holdout_is_disjoint_and_reproducible(self):
        pool = list(range(20))
        chosen = holdout(pool, [0, 2, 5], 12, 42)
        self.assertEqual(chosen, holdout(pool, [0, 2, 5], 12, 42))
        self.assertFalse(set(chosen) & {0, 2, 5})
        self.assertEqual(len(set(chosen)), 12)
        with self.assertRaises(ValueError):
            holdout(pool, [1, 3], 19, 42)

    def test_all_attempts_and_repeated_roots(self):
        observed = [cascade(2, 3), cascade(2, 5), cascade(6, 7)]
        sizes = [1, 1, 4, 2, 3, 8]
        draws = iter(sizes)
        sims = run_model(None, observed, lambda graph, root, rng: next(draws),
                         wrap=lambda size, root: cascade(root, size), runs=2, seed=42)
        self.assertEqual([c.size for c in sims], sizes)
        row = score(observed, sims, n_boot=20)
        self.assertAlmostEqual(row["rho"], 1)
        self.assertAlmostEqual(row["seed_only"], 2/6)
        self.assertAlmostEqual(row["W1_logsize"], wasserstein_distance(
            np.log10([3, 5, 7]), np.log10(sizes)))
        self.assertEqual(half_time(sims[0]), 0)
        self.assertEqual(half_time(cascade(1, 4)), 1/3)
        with self.assertRaises(ValueError):
            replicate_sizes(observed, sims[:-1])
        with self.assertRaises(ValueError):
            replicate_sizes(observed, sims[::-1])

    def test_seed_is_input_only_and_weight_is_capped(self):
        a = SimpleNamespace(root_local=1, y=np.array([1, 1, 0]))
        b = SimpleNamespace(root_local=0, y=np.array([1, 0, 0]))
        np.testing.assert_array_equal(candidate_mask([a, b]), [1, 0, 1, 0, 1, 1])
        self.assertEqual(positive_weight([a, b]), 3)
        self.assertEqual(positive_weight([a] + [b] * 30), 50)
