"""
Unit and Property Tests for Book 1 Chapter 7 (Purged & Embargoed Cross-Validation)
"""

import unittest
import pandas as pd
import numpy as np
from src.validation.cross_validation import PurgedKFold, get_train_times


class TestB1CH7CV(unittest.TestCase):

    def setUp(self):
        dates = pd.date_range("2026-01-01", periods=100, freq="1D")
        self.X = pd.DataFrame({"feat": np.random.randn(100)}, index=dates)
        # Event lifespan: each event lasts 5 days
        self.t1 = pd.Series(dates + pd.Timedelta(days=5), index=dates)

    def test_purged_kfold_no_overlap(self):
        pkf = PurgedKFold(n_splits=3, t1=self.t1, pct_embargo=0.02)
        
        for train_idx, test_idx in pkf.split(self.X):
            test_start = self.X.index[test_idx[0]]
            test_end = self.t1.loc[self.X.index[test_idx[-1]]]
            
            # Verify that no train sample has lifespan overlapping with [test_start, test_end]
            train_t0 = self.X.index[train_idx]
            train_t1 = self.t1.loc[train_t0]
            
            # Condition 1: train ends before test starts OR train starts after test ends
            has_overlap = ~((train_t1 < test_start) | (train_t0 > test_end))
            self.assertFalse(has_overlap.any(), "Purged CV allowed overlapping training label!")


if __name__ == '__main__':
    unittest.main()