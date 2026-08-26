"""
Unit and Property Tests for Book 8 (Tsay: GARCH & VaR/CVaR)
"""

import unittest
import pandas as pd
import numpy as np
from src.features.garch_vol import fit_garch11
from src.risk.var_cvar import compute_var_cvar


class TestB8Tsay(unittest.TestCase):

    def test_garch11_fitting(self):
        np.random.seed(42)
        n = 300
        # Synthetic ARCH/GARCH volatility clustering
        returns = np.zeros(n)
        sigma_sq = np.zeros(n)
        sigma_sq[0] = 0.0004
        for t in range(1, n):
            sigma_sq[t] = 0.00001 + 0.1 * (returns[t - 1] ** 2) + 0.85 * sigma_sq[t - 1]
            returns[t] = np.random.normal(0, np.sqrt(sigma_sq[t]))
            
        res = fit_garch11(pd.Series(returns))
        self.assertIn("long_run_vol", res)
        self.assertIn("current_vol", res)
        self.assertGreater(res["alpha"] + res["beta"], 0.5)

    def test_var_cvar_properties(self):
        np.random.seed(42)
        returns = pd.Series(np.random.normal(0.001, 0.02, 500))
        
        hist_risk = compute_var_cvar(returns, confidence_level=0.99, method="historical")
        cf_risk = compute_var_cvar(returns, confidence_level=0.99, method="cornish_fisher")
        
        # Expected Shortfall (CVaR) must always be greater than or equal to Value at Risk (VaR)
        self.assertGreaterEqual(hist_risk["cvar"], hist_risk["var"])
        self.assertGreaterEqual(cf_risk["cvar"], cf_risk["var"])


if __name__ == '__main__':
    unittest.main()