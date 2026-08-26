"""
Unit and Property Tests for Book 1 Chapter 8 (Feature Importance)
"""

import unittest
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from src.validation.cross_validation import PurgedKFold
from src.validation.feature_importance import get_mda_importance


class TestB1CH8Importance(unittest.TestCase):

    def test_purged_mda_importance(self):
        np.random.seed(42)
        dates = pd.date_range("2026-01-01", periods=150, freq="1D")
        
        # Feature 1 is true signal, Feature 2 is pure noise
        true_signal = np.random.randn(150)
        noise = np.random.randn(150)
        
        X = pd.DataFrame({"signal": true_signal, "noise": noise}, index=dates)
        y = pd.Series((true_signal > 0).astype(int), index=dates)
        t1 = pd.Series(dates + pd.Timedelta(days=1), index=dates)
        
        clf = RandomForestClassifier(n_estimators=10, random_state=42)
        cv = PurgedKFold(n_splits=3, t1=t1, pct_embargo=0.01)
        
        mda = get_mda_importance(clf, X, y, cv=cv, scoring="accuracy", random_state=42)
        self.assertIn("mean_importance", mda.columns)
        self.assertEqual(len(mda), 2)
        # The true signal feature must have higher importance than pure noise
        self.assertGreater(mda.loc["signal", "mean_importance"], mda.loc["noise", "mean_importance"])


if __name__ == '__main__':
    unittest.main()