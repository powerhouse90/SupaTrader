"""
Unit and Property Tests for Book 1 Chapter 9 (Tuning)
"""

import unittest
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from src.validation.cross_validation import PurgedKFold
from src.models.tuning import LogUniform, purged_random_search


class TestB1CH9Tuning(unittest.TestCase):

    def test_log_uniform_and_search(self):
        lu = LogUniform(1e-3, 1.0)
        samples = lu.rvs(100, random_state=42)
        self.assertTrue((samples >= 1e-3).all() and (samples <= 1.0).all())
        
        dates = pd.date_range("2026-01-01", periods=60, freq="1D")
        X = pd.DataFrame({"f1": np.random.randn(60), "f2": np.random.randn(60)}, index=dates)
        y = pd.Series((X["f1"] > 0).astype(int), index=dates)
        
        cv = PurgedKFold(n_splits=2)
        param_dist = {"n_estimators": [5, 10], "max_depth": [2, 3]}
        
        res = purged_random_search(RandomForestClassifier(), param_dist, X, y, cv=cv, n_iter=2, random_state=42)
        self.assertIn("best_params", res)
        self.assertIn("best_score", res)


if __name__ == '__main__':
    unittest.main()