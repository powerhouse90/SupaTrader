"""
Unit & Property Tests for AutonomousRetrainingOrchestrator and Model Hot-Swapper
"""

import unittest
import time
import pandas as pd
import numpy as np
from pathlib import Path
from src.engine.scheduler import AutonomousRetrainingOrchestrator


class TestRetrainingOrchestrator(unittest.TestCase):

    def setUp(self):
        self.test_model_path = Path("models/test_model_swap.pkl")
        self.orchestrator = AutonomousRetrainingOrchestrator(
            symbol="BTC",
            model_save_path=self.test_model_path,
            min_win_rate=0.50,
            max_brier_score=0.30
        )

    def tearDown(self):
        if self.test_model_path.exists():
            self.test_model_path.unlink()

    def test_feature_engineering_and_labeling(self):
        np.random.seed(42)
        n = 300
        returns = np.random.normal(0.0005, 0.015, n)
        prices = 77000.0 * np.exp(np.cumsum(returns))
        df = pd.DataFrame({
            "timestamp_open": np.arange(n) * 3600000,
            "timestamp_close": (np.arange(n) + 1) * 3600000,
            "open": prices * 0.999,
            "high": prices * 1.005,
            "low": prices * 0.995,
            "close": prices,
            "volume": np.random.uniform(10, 50, n),
            "dollar_volume": np.random.uniform(500000, 2000000, n),
            "tick_count": np.random.randint(100, 500, n)
        })

        X, y_pri, y_meta = self.orchestrator.engineer_features(df)
        self.assertFalse(X.empty)
        self.assertEqual(len(X), len(y_pri))
        self.assertEqual(len(X), len(y_meta))
        self.assertIn("feat_ffd", X.columns)
        self.assertIn("feat_cs_spread", X.columns)
        self.assertIn("feat_norm_vol", X.columns)

    def test_drift_detection(self):
        np.random.seed(42)
        X_stable = pd.DataFrame({
            "feat_ffd": np.random.normal(0, 1, 200),
            "feat_cs_spread": np.random.normal(0.001, 0.0002, 200)
        })
        res_stable = self.orchestrator.check_drift(X_stable)
        self.assertFalse(res_stable["any_drift"])

    def test_execute_retraining_lifecycle(self):
        res = self.orchestrator.execute_retraining()
        self.assertIn("success", res)
        if res["success"]:
            self.assertIn("hot_swap_payload", res)
            self.assertIn("metrics", res)
            self.assertTrue(self.test_model_path.exists())
            self.assertGreaterEqual(res["metrics"]["win_rate_pct"], 50.0)


if __name__ == '__main__':
    unittest.main()
