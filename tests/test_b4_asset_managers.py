"""
Unit and Property Tests for Book 4 (Machine Learning for Asset Managers)
"""

import unittest
import pandas as pd
import numpy as np
from src.risk.denoise import marcenko_pastur_pdf, denoise_covariance
from src.labeling.trend_scanning import trend_scanning_labels
from src.risk.nco import nco_portfolio


class TestB4AssetManagers(unittest.TestCase):

    def test_marcenko_pastur_and_denoising(self):
        evals, pdf = marcenko_pastur_pdf(var=1.0, q=2.0)
        self.assertEqual(len(evals), 1000)
        self.assertTrue((pdf >= 0).all())
        
        # Test Covariance Denoising
        np.random.seed(42)
        returns = pd.DataFrame(np.random.normal(0, 0.02, (200, 10)))
        cov = returns.cov()
        
        cov_clean = denoise_covariance(cov, q=20.0, detone=False)
        self.assertEqual(cov_clean.shape, (10, 10))
        # Denoised covariance must be positive semi-definite
        eigenvalues = np.linalg.eigvalsh(cov_clean.values)
        self.assertTrue((eigenvalues >= -1e-6).all())

    def test_trend_scanning_labels(self):
        dates = pd.date_range("2026-01-01", periods=100, freq="1D")
        # Clear upward trending price path
        prices = pd.Series(np.linspace(100, 200, 100) + np.random.normal(0, 1, 100), index=dates)
        
        labels_df = trend_scanning_labels(prices, horizons=[5, 10, 15], min_t_stat=2.0)
        self.assertIn("t_stat", labels_df.columns)
        self.assertIn("label", labels_df.columns)
        # Upward trend must produce mostly positive (+1) labels
        pos_ratio = (labels_df["label"] == 1).mean()
        self.assertGreater(pos_ratio, 0.70)

    def test_nco_portfolio_weights(self):
        np.random.seed(42)
        returns = pd.DataFrame({
            "BTC": np.random.normal(0, 0.04, 200),
            "ETH": np.random.normal(0, 0.04, 200),
            "SOL": np.random.normal(0, 0.06, 200),
            "USDC": np.random.normal(0, 0.001, 200)
        })
        
        weights = nco_portfolio(returns, n_clusters=2, denoise=True)
        self.assertEqual(len(weights), 4)
        self.assertAlmostEqual(weights.sum(), 1.0, places=4)
        self.assertTrue((weights >= 0).all())


if __name__ == '__main__':
    unittest.main()