"""
Unit and Property Tests for Book 1 Chapters 13, 15, 17, 18, 19, 20
"""

import unittest
import pandas as pd
import numpy as np
from src.models.synthetic_data import generate_ou_path, generate_heston_path
from src.models.strategy_risk import implied_precision, implied_betting_frequency
from src.features.structural_breaks import get_sadf_series
from src.features.entropy import shannon_entropy, lempel_ziv_entropy
from src.features.microstructure import kyle_lambda, amihud_illiquidity
from src.engine.parallel import molecule_partition


class TestB1AdvancedChapters(unittest.TestCase):

    def test_synthetic_paths(self):
        ou = generate_ou_path(s0=100, theta=0.2, mu=100, sigma=2.0, n_steps=100)
        self.assertEqual(len(ou), 100)
        
        heston_p, heston_v = generate_heston_path(s0=100, v0=0.04, kappa=1.5, v_bar=0.04, xi=0.2, rho=-0.7, n_steps=100)
        self.assertEqual(len(heston_p), 100)
        self.assertTrue((heston_v > 0).all())

    def test_strategy_risk_math(self):
        # Target Sharpe 2.0 with 252 annual bets and 1:1 win/loss payout
        p_star = implied_precision(target_sr=2.0, win_loss_ratio=1.0, betting_frequency_n=252)
        self.assertGreater(p_star, 0.50)
        self.assertLess(p_star, 0.65)
        
        n_star = implied_betting_frequency(target_sr=2.0, win_loss_ratio=1.0, precision_p=p_star)
        self.assertAlmostEqual(n_star, 252, delta=2.0)

    def test_structural_breaks_sadf(self):
        np.random.seed(42)
        # Exponential explosive segment
        prices = pd.Series(np.concatenate([np.linspace(100, 110, 30), np.exp(np.linspace(4.7, 5.5, 20))]))
        sadf = get_sadf_series(prices, min_window=15)
        self.assertEqual(len(sadf), 50)
        valid = sadf.dropna()
        self.assertGreater(len(valid), 0)

    def test_entropy_estimators(self):
        # Low entropy deterministic pattern
        deterministic = pd.Series([1, 1, 1, 1, 1, 1, 1, 1])
        h_det = shannon_entropy(deterministic)
        self.assertEqual(h_det, 0.0)
        
        # High entropy uniform coin flips
        uniform = pd.Series([1, -1] * 50)
        h_uni = shannon_entropy(uniform)
        self.assertAlmostEqual(h_uni, 1.0, places=4)
        
        lz = lempel_ziv_entropy("1010101010101010")
        self.assertGreater(lz, 0.0)

    def test_kyle_and_amihud(self):
        dp = pd.Series([1.0, -1.0, 2.0, -2.0] * 20)
        signed_vol = pd.Series([100.0, -100.0, 200.0, -200.0] * 20)
        lam = kyle_lambda(dp, signed_vol, window=10)
        self.assertEqual(len(lam), 80)
        
        ret = pd.Series([0.01, 0.02, 0.03] * 10)
        dv = pd.Series([10000.0, 20000.0, 30000.0] * 10)
        illiq = amihud_illiquidity(ret, dv, window=5)
        self.assertEqual(len(illiq), 30)

    def test_molecule_partitioning(self):
        tasks = list(range(100))
        molecules = molecule_partition(tasks, n_molecules=4)
        self.assertEqual(len(molecules), 4)
        self.assertEqual(sum(len(m) for m in molecules), 100)


if __name__ == '__main__':
    unittest.main()