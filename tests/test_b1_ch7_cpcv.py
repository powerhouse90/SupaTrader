"""
Unit and Property Tests for Book 1 Chapter 7 & 12 (CPCV)
"""

import unittest
import pandas as pd
import numpy as np
from src.validation.cross_validation import CombinatorialPurgedKFold


class TestB1CH7CPCV(unittest.TestCase):

    def test_cpcv_combinations_count(self):
        dates = pd.date_range("2026-01-01", periods=100, freq="1D")
        X = pd.DataFrame({"feat": np.random.randn(100)}, index=dates)
        
        # 5 groups, choose 2 test groups -> (5 choose 2) = 10 combinatorial splits
        cpcv = CombinatorialPurgedKFold(n_splits=5, n_test_splits=2)
        splits = list(cpcv.split(X))
        self.assertEqual(len(splits), 10)
        
        for train_idx, test_idx in splits:
            self.assertGreater(len(train_idx), 0)
            self.assertGreater(len(test_idx), 0)


if __name__ == '__main__':
    unittest.main()