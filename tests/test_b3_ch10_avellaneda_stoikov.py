"""
Unit and Property Tests for Book 3 Chapter 10 (Avellaneda-Stoikov Market Making)
"""

import unittest
from src.execution.market_making import avellaneda_stoikov_quotes


class TestB3CH10AvellanedaStoikov(unittest.TestCase):

    def test_reservation_price_and_quote_skew(self):
        mid = 100.0
        sigma = 0.02
        gamma = 0.5
        k = 1.5
        t_rem = 1.0
        
        # Case 1: Long Inventory (q = +5) -> Reservation price < mid, bid spread wider, ask spread tighter
        r_long, delta_b_long, delta_a_long, (bid_long, ask_long) = avellaneda_stoikov_quotes(
            mid_price=mid,
            current_inventory_q=5.0,
            volatility_sigma=sigma,
            gamma_risk_aversion=gamma,
            k_order_intensity=k,
            time_remaining_t=t_rem
        )
        self.assertLess(r_long, mid)
        self.assertGreater(delta_b_long, delta_a_long)
        self.assertLess(bid_long, mid)
        self.assertGreater(ask_long, mid)
        
        # Case 2: Short Inventory (q = -5) -> Reservation price > mid, bid spread tighter, ask spread wider
        r_short, delta_b_short, delta_a_short, (bid_short, ask_short) = avellaneda_stoikov_quotes(
            mid_price=mid,
            current_inventory_q=-5.0,
            volatility_sigma=sigma,
            gamma_risk_aversion=gamma,
            k_order_intensity=k,
            time_remaining_t=t_rem
        )
        self.assertGreater(r_short, mid)
        self.assertLess(delta_b_short, delta_a_short)


if __name__ == '__main__':
    unittest.main()