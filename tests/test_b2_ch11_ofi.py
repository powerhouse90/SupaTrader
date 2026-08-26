"""
Unit and Property Tests for Book 2 Chapter 11 & 12 (OFI & Square-Root Impact)
"""

import unittest
import pandas as pd
import numpy as np
from src.features.order_flow import compute_level1_ofi
from src.execution.impact_model import square_root_price_impact, expected_slippage_cost


class TestB2CH11OFI(unittest.TestCase):

    def test_level1_ofi_boundary_conditions(self):
        # Case 1: Best bid increases in price -> e_b = bv[i]
        # Case 2: Best bid unchanged, volume increases -> e_b = delta v
        # Case 3: Best ask increases in price -> e_a = -av[i]
        bid_p = pd.Series([100.0, 101.0, 101.0])
        bid_v = pd.Series([10.0, 20.0, 30.0])
        ask_p = pd.Series([102.0, 102.0, 103.0])
        ask_v = pd.Series([15.0, 15.0, 25.0])
        
        ofi = compute_level1_ofi(bid_p, bid_v, ask_p, ask_v)
        self.assertEqual(len(ofi), 3)
        self.assertEqual(ofi.iloc[0], 0.0)
        # Step 1: bp 100->101 (e_b = 20), ap 102->102, av 15->15 (e_a = 0) => OFI = 20 - 0 = 20
        self.assertEqual(ofi.iloc[1], 20.0)

    def test_square_root_impact_scaling(self):
        # Order 1% of ADV (Q/V = 0.01) with 5% daily volatility
        impact = square_root_price_impact(order_size_q=100.0, adv_volume_v=10000.0, daily_volatility=0.05, y_constant=0.6)
        # I = 0.6 * 0.05 * sqrt(0.01) = 0.6 * 0.05 * 0.1 = 0.0030 (30 bps)
        self.assertAlmostEqual(impact, 0.0030, places=5)
        
        # Expected slippage = 0.5 * impact = 15 bps
        slippage = expected_slippage_cost(order_size_q=100.0, adv_volume_v=10000.0, daily_volatility=0.05, y_constant=0.6)
        self.assertAlmostEqual(slippage, 0.0015, places=5)


if __name__ == '__main__':
    unittest.main()