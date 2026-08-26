"""
Unit and Property Tests for Book 1 Chapter 8 (SFI)
"""

import unittest
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from src.validation.cross_validation import PurgedKFold
from src.validation.feature_importance import get_sfi_importance


class TestB1CH8SFI(unittest.TestCase):

    def test_sfi_isolation(self):
        np.random.seed(42)
        dates = pd.date_range("2026-01-01", periods=100, freq="1D")
        
        signal = np.random.randn(100)
        noise = np.random.randn(100)
        
        X = pd.DataFrame({"signal": signal, "noise": noise}, index=dates)
        y = pd.Series((signal > 0).astype(int), index=dates)
        
        clf = RandomForestClassifier(n_estimators=10, random_state=42)
        cv = PurgedKFold(n_splits=3)
        
        sfi = get_sfi_importance(clf, X, y, cv=cv)
        self.assertEqual(len(sfi), 2)
        self.assertGreater(sfi.loc["signal", "mean_score"], sfi.loc["noise", "mean_score"])


if __name__ == '__main__':
    unittest.main()