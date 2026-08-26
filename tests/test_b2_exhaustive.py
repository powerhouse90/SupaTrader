"""
Unit and Property Tests for Book 2 Exhaustive Modules (Ch 2, 5, 8, 13, 16)
"""

import unittest
import pandas as pd
import numpy as np
from src.features.microstructure_noise import volatility_signature_plot, epps_effect_correlation
from src.features.queue_dynamics import expected_queue_depletion_time, santa_fe_equilibrium_spread
from src.execution.propagator import power_law_propagator_kernel, simulate_propagator_price
from src.features.mrr_spread import fit_mrr_model


class TestB2Exhaustive(unittest.TestCase):

    def test_volatility_signature_and_epps(self):
        np.random.seed(42)
        # Price with bid-ask bounce noise
        true_rw = np.cumsum(np.random.normal(0, 1, 1000))
        noise = np.random.choice([-0.5, 0.5], size=1000)
        p_noisy = pd.Series(100.0 + true_rw + noise)
        
        sig = volatility_signature_plot(p_noisy, lags=[1, 2, 5, 10, 20])
        self.assertIn("realized_var", sig.columns)
        # Signature plot at lag 1 should be higher due to bid-ask bounce variance
        self.assertGreater(sig.loc[1, "realized_var"], sig.loc[20, "realized_var"])
        
        # Epps effect on cross-asset
        p_b = pd.Series(100.0 + true_rw + np.random.normal(0, 0.5, 1000))
        epps = epps_effect_correlation(p_noisy, p_b, lags=[1, 5, 20])
        self.assertGreater(epps.loc[20, "correlation"], epps.loc[1, "correlation"])

    def test_queue_and_santa_fe(self):
        # Queue of 100 contracts, 10 contracts/sec market orders, 0.1 cancellation rate
        t_deplete = expected_queue_depletion_time(queue_size_q0=100, market_order_rate_mu=10, cancellation_rate_nu0=0.1)
        self.assertGreater(t_deplete, 0.0)
        self.assertLess(t_deplete, 10.0) # Faster than without cancellations (100/10=10s)
        
        spread_sf = santa_fe_equilibrium_spread(limit_placement_rate_alpha=5.0, market_order_rate_mu=2.0, cancellation_rate_delta=0.5)
        self.assertGreater(spread_sf, 0.0)

    def test_propagator_simulation(self):
        signs = np.array([1, 1, 1, 1, 1, -1, -1, -1, -1, -1])
        vols = np.array([10.0] * 10)
        
        prices = simulate_propagator_price(signs, vols, p0=100.0)
        self.assertEqual(len(prices), 10)
        # Buy streak should drive price up
        self.assertGreater(prices[4], 100.0)

    def test_mrr_decomposition(self):
        # Synthetic trade flow with positive autocorrelation
        np.random.seed(42)
        n = 500
        eps = np.zeros(n)
        for i in range(1, n):
            eps[i] = eps[i - 1] if np.random.rand() < 0.7 else -eps[i - 1]
            
        # Price change with spread bounce and information
        dp = 0.5 * eps + 0.1 * np.random.randn(n)
        
        res = fit_mrr_model(pd.Series(dp), pd.Series(eps))
        self.assertIn("adverse_selection_theta", res)
        self.assertIn("order_processing_phi", res)
        self.assertGreater(res["estimated_spread"], 0.0)


if __name__ == '__main__':
    unittest.main()