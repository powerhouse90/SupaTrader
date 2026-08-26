"""
Unit and Property Tests for Book 3 Chapter 6 (Almgren-Chriss Optimal Execution)
"""

import unittest
import numpy as np
from src.execution.optimal_execution import almgren_chriss_trajectory


class TestB3CH6AlmgrenChriss(unittest.TestCase):

    def test_trajectory_boundary_conditions(self):
        Q = 1000.0
        T = 1.0
        n_steps = 10
        
        # Test 1: Zero risk aversion -> linear TWAP
        times, q_twap, nu_twap = almgren_chriss_trajectory(Q, T, n_steps, phi_risk_aversion=0.0, eta_temp_impact=0.1)
        self.assertAlmostEqual(q_twap[0], Q, places=4)
        self.assertAlmostEqual(q_twap[-1], 0.0, places=4)
        np.testing.assert_allclose(nu_twap, 1000.0)
        
        # Test 2: High risk aversion -> front-loaded liquidation (concave decay)
        times, q_risk, nu_risk = almgren_chriss_trajectory(Q, T, n_steps, phi_risk_aversion=10.0, eta_temp_impact=0.1)
        self.assertAlmostEqual(q_risk[0], Q, places=4)
        self.assertAlmostEqual(q_risk[-1], 0.0, places=4)
        # Front-loaded: remaining inventory at halfway point must be strictly less than half of Q
        mid_idx = n_steps // 2
        self.assertLess(q_risk[mid_idx], Q / 2.0)


if __name__ == '__main__':
    unittest.main()