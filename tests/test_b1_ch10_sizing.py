"""
Unit and Property Tests for Book 1 Chapter 10 (Bet Sizing)
"""

import unittest
import pandas as pd
import numpy as np
from src.risk.sizing import get_bet_size, get_active_bet_sizes, continuous_kelly_size


class TestB1CH10Sizing(unittest.TestCase):

    def test_bet_size_monotonicity_and_bounds(self):
        # High confidence (p = 0.9) -> large positive size close to 1.0
        size_high = get_bet_size(0.9)
        self.assertGreater(size_high, 0.7)
        self.assertLessEqual(size_high, 1.0)
        
        # Neutral confidence (p = 0.5) -> 0 size
        size_neutral = get_bet_size(0.5)
        self.assertAlmostEqual(size_neutral, 0.0, places=3)
        
        # Low confidence (p = 0.1) -> large negative size close to -1.0
        size_low = get_bet_size(0.1)
        self.assertLess(size_low, -0.7)
        self.assertGreaterEqual(size_low, -1.0)

    def test_continuous_kelly_size(self):
        # 60% win rate with 1.0 win/loss payout -> Kelly f* = 0.6 - 0.4/1 = 0.20
        # Half-Kelly = 0.10
        k_size = continuous_kelly_size(win_prob=0.6, win_loss_ratio=1.0, fractional_kelly=0.5)
        self.assertAlmostEqual(k_size, 0.10, places=4)
        
        # Negative edge -> Kelly size 0
        k_loss = continuous_kelly_size(win_prob=0.4, win_loss_ratio=1.0, fractional_kelly=0.5)
        self.assertEqual(k_loss, 0.0)

    def test_active_bet_averaging(self):
        dates = pd.date_range("2026-01-01", periods=10, freq="1D")
        events = pd.DataFrame({
            "t1": [dates[3], dates[5]],
            "prob": [0.8, 0.8],
            "side": [1.0, 1.0]
        }, index=[dates[0], dates[2]])
        
        avg_sizes = get_active_bet_sizes(events, dates)
        self.assertEqual(len(avg_sizes), 10)
        self.assertGreater(avg_sizes.loc[dates[2]], 0)


if __name__ == '__main__':
    unittest.main()