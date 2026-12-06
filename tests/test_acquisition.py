"""CPU tests for acquisition policies (cell 81 rules)."""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from sciloop import acquisition as acq
from sciloop.config import load_config
from tests.helpers import REAL_ROOT

SEEDS = load_config().seeds


class TestRules(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(1)
        self.mu = r.normal(0.1, 0.3, 1000)
        self.sigma = r.gamma(2.0, 0.01, 1000)

    def test_greedy_lowest_mean_first(self):
        idx = acq.select("greedy", self.mu, self.sigma, 100, round_number=5, seeds=SEEDS)
        self.assertEqual(idx.tolist(), np.argsort(self.mu)[:100].tolist())
        self.assertTrue(np.all(np.diff(self.mu[idx]) >= 0))
        self.assertLessEqual(self.mu[idx].max(), np.delete(self.mu, idx).min())

    def test_uncertainty_highest_std_first(self):
        idx = acq.select("uncertainty", self.mu, self.sigma, 100, round_number=5, seeds=SEEDS)
        self.assertTrue(np.all(np.diff(self.sigma[idx]) <= 0))
        self.assertGreaterEqual(self.sigma[idx].min(), np.delete(self.sigma, idx).max())

    def test_hybrid_matches_cell81_formula(self):
        mu_z = (self.mu - self.mu.mean()) / (self.mu.std() + 1e-8)
        s_z = (self.sigma - self.sigma.mean()) / (self.sigma.std() + 1e-8)
        idx = acq.select("hybrid", self.mu, self.sigma, 100, round_number=5, seeds=SEEDS)
        self.assertEqual(idx.tolist(), np.argsort(mu_z - s_z, kind="stable")[:100].tolist())

    def test_hybrid_invariant_to_positive_affine_rescaling(self):
        a = acq.select("hybrid", self.mu, self.sigma, 100, round_number=5, seeds=SEEDS)
        b = acq.select("hybrid", 2.0 * self.mu + 0.3, 3.0 * self.sigma, 100, round_number=5, seeds=SEEDS)
        self.assertEqual(a.tolist(), b.tolist())

    def test_stable_tie_break(self):
        mu = np.array([0.0, -1.0, 0.0, -1.0, 0.0])
        sigma = np.array([1.0, 1.0, 2.0, 2.0, 1.0])
        self.assertEqual(acq.greedy(mu, sigma, 3).tolist(), [1, 3, 0])
        self.assertEqual(acq.uncertainty(mu, sigma, 3).tolist(), [2, 3, 0])

    def test_random_schedule(self):
        n = len(self.mu)
        r1 = acq.select("random", self.mu, self.sigma, 100, round_number=1, seeds=SEEDS)
        self.assertEqual(r1.tolist(), np.random.default_rng(43).choice(n, 100, replace=False).tolist())
        r5a = acq.select("random", self.mu, self.sigma, 100, round_number=5, seeds=SEEDS)
        r5b = acq.select("random", self.mu, self.sigma, 100, round_number=5, seeds=SEEDS)
        r6 = acq.select("random", self.mu, self.sigma, 100, round_number=6, seeds=SEEDS)
        self.assertEqual(r5a.tolist(), r5b.tolist())
        self.assertNotEqual(r5a.tolist(), r6.tolist())
        self.assertEqual(r5a.tolist(), np.random.default_rng([43, 5]).choice(n, 100, replace=False).tolist())
        # independent of predictions
        r5c = acq.select("random", self.mu[::-1], self.sigma, 100, round_number=5, seeds=SEEDS)
        self.assertEqual(r5a.tolist(), r5c.tolist())

    def test_random_requires_rng(self):
        with self.assertRaises(ValueError):
            acq.random(self.mu, self.sigma, 10)

    def test_unknown_rule(self):
        with self.assertRaises(KeyError):
            acq.select("ucb", self.mu, self.sigma, 10, round_number=2, seeds=SEEDS)

    def test_k_unique(self):
        for rule in acq.RULES:
            idx = acq.select(rule, self.mu, self.sigma, 100, round_number=2, seeds=SEEDS)
            self.assertEqual(len(set(idx.tolist())), 100)


@unittest.skipUnless(REAL_ROOT, "set SCILOOP_TEST_ROOT to a copy of /workspace/ENM5310")
class TestRound1Reproduction(unittest.TestCase):
    """Stable-sort rules reproduce the recorded cell 81 Round 1 files exactly."""

    def test_all_policies(self):
        root = Path(REAL_ROOT)
        pool = pd.read_csv(root / "initial_unlabeled_pool.csv")
        mu, sigma = pool.predicted_e_above_hull.to_numpy(), pool.uncertainty.to_numpy()
        for rule in acq.RULES:
            with self.subTest(rule=rule):
                idx = acq.select(rule, mu, sigma, 100, round_number=1, seeds=SEEDS)
                rec = pd.read_csv(root / f"round_01_{rule}_selected.csv")
                self.assertEqual(pool.material_id.iloc[idx].tolist(), rec.material_id.tolist())


if __name__ == "__main__":
    unittest.main()
