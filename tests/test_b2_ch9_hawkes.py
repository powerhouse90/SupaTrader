"""
Unit and Property Tests for Book 2 Chapter 9 (Hawkes Processes)
"""

import unittest
import numpy as np
from src.features.hawkes import compute_hawkes_intensity


class TestB2CH9Hawkes(unittest.TestCase):

    def test_hawkes_intensity_and_branching(self):
        # Clustered trade arrival timestamps (seconds)
        ts = np.array([0.0, 0.1, 0.2, 0.25, 10.0, 10.05])
        mu, alpha, beta = 1.0, 2.0, 4.0
        
        lam, eta = compute_hawkes_intensity(ts, mu, alpha, beta)
        self.assertEqual(len(lam), len(ts))
        # Branching ratio eta = alpha / beta = 2/4 = 0.5
        self.assertAlmostEqual(eta, 0.5, places=4)
        # In clustered window (t=0.25), intensity must be much higher than baseline mu
        self.assertGreater(lam[3], mu + alpha)
        # After long quiet period (t=10.0), intensity decays back close to baseline
        self.assertLess(lam[4], lam[3])


if __name__ == '__main__':
    unittest.main()