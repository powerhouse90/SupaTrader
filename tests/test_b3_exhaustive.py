"""
Unit and Property Tests for Book 3 Exhaustive Modules (Ch 4, 7, 8, 9)
"""

import unittest
import pandas as pd
import numpy as np
from src.features.seasonality import compute_diurnal_volume_profile, deseasonalize_volume
from src.execution.optimal_execution_alpha import execution_trajectory_with_alpha
from src.execution.hybrid_execution import decide_order_type, pov_execution_schedule


class TestB3Exhaustive(unittest.TestCase):

    def test_diurnal_seasonality(self):
        dates = pd.date_range("2026-01-01", periods=48, freq="1h")
        # Higher volume at open/close hours
        vols = [1000.0 if (d.hour in (9, 10, 15, 16)) else 200.0 for d in dates]
        df_bars = pd.DataFrame({"volume": vols}, index=dates)
        
        phi = compute_diurnal_volume_profile(df_bars, volume_col="volume", time_bin_minutes=60)
        self.assertAlmostEqual(phi.mean(), 1.0, places=2)
        # Peak hours must have phi > 1.0
        self.assertGreater(phi.loc[9], 1.0)
        
        deseason = deseasonalize_volume(df_bars["volume"], phi, time_bin_minutes=60)
        self.assertEqual(len(deseason), 48)

    def test_alpha_tilted_execution(self):
        Q = 1000.0
        T = 1.0
        n_steps = 10
        
        # Bullish alpha signal (alpha_0 > 0) -> Front-loaded liquidation
        times, q_bull = execution_trajectory_with_alpha(
            total_shares_q=Q, time_horizon_t=T, n_steps=n_steps,
            alpha_0=0.05, decay_rho=0.5, phi_risk_aversion=1.0, eta_temp_impact=0.1
        )
        self.assertEqual(len(q_bull), n_steps + 1)
        self.assertAlmostEqual(q_bull[0], Q, places=2)

    def test_hybrid_decision_and_pov(self):
        # When spread is large and adverse selection is low, Maker is strictly preferred
        res_maker = decide_order_type(
            spread=0.010, order_size=10.0, temp_impact_eta=0.001,
            limit_half_spread=0.002, adverse_selection_cost=0.001
        )
        self.assertTrue(res_maker["use_limit_order"])
        self.assertGreater(res_maker["cost_savings"], 0.0)
        
        # POV schedule
        mkt_vols = np.array([1000.0, 2000.0, 1500.0, 500.0])
        pov_slices = pov_execution_schedule(total_shares_q=500.0, expected_market_volumes=mkt_vols, target_pov_rate=0.10)
        self.assertAlmostEqual(np.sum(pov_slices), 500.0, places=4)
        # Higher volume bucket must get higher slice
        self.assertGreater(pov_slices[1], pov_slices[3])


if __name__ == '__main__':
    unittest.main()