"""
Unit and Property Tests for Book 1 Chapter 19 (Microstructural Features)
"""

import unittest
import pandas as pd
import numpy as np
from src.features.microstructure import corwin_schultz_spread, roll_spread, vpin_toxicity


class TestB1CH19Microstructure(unittest.TestCase):

    def test_corwin_schultz_spread(self):
        high = pd.Series([102, 103, 104, 103, 105, 106, 107])
        low = pd.Series([98, 99, 100, 99, 101, 102, 103])
        
        spread = corwin_schultz_spread(high, low)
        valid = spread.dropna()
        self.assertTrue((valid >= 0).all())

    def test_vpin_toxicity(self):
        # 100 buyer trades followed by 100 seller trades
        trade_df = pd.DataFrame({
            "volume": [10.0] * 200,
            "side": [1] * 100 + [-1] * 100
        })
        
        vpin = vpin_toxicity(trade_df, bucket_volume=100.0, n_buckets=5)
        valid_vpin = vpin.dropna()
        self.assertGreater(len(valid_vpin), 0)
        self.assertTrue((valid_vpin >= 0).all() and (valid_vpin <= 1.0).all())


if __name__ == '__main__':
    unittest.main()