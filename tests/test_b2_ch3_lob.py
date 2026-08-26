"""
Unit and Property Tests for Book 2 Chapter 3 & 4 (LOB Mechanics & Micro-Price)
"""

import unittest
import pandas as pd
import numpy as np
from src.features.order_flow import compute_micro_price, compute_book_skew


class TestB2CH3LOB(unittest.TestCase):

    def test_micro_price_and_skew(self):
        # Bid = 100 with size 90, Ask = 102 with size 10 -> Massive buy pressure
        bid_p = pd.Series([100.0])
        ask_p = pd.Series([102.0])
        bid_v = pd.Series([90.0])
        ask_v = pd.Series([10.0])
        
        micro_p, drift = compute_micro_price(bid_p, ask_p, bid_v, ask_v)
        skew = compute_book_skew(bid_v, ask_v)
        
        # Mid is 101.0. Micro-price = (90*102 + 10*100)/100 = 101.8
        self.assertAlmostEqual(micro_p.iloc[0], 101.8, places=4)
        self.assertAlmostEqual(drift.iloc[0], 0.8, places=4)
        # Skew = (90 - 10)/100 = 0.8
        self.assertAlmostEqual(skew.iloc[0], 0.8, places=4)


if __name__ == '__main__':
    unittest.main()