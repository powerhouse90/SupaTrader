"""
Unit and Property Tests for Book 1 Chapter 4 (Sample Weights & Bootstrapping)
"""

import unittest
import pandas as pd
import numpy as np
from src.models.weights import num_co_events, sample_tw, sample_return_attribution, get_time_decay
from src.models.bootstrap import get_indicator_matrix, get_avg_uniqueness, seq_bootstrap


class TestB1CH4Weights(unittest.TestCase):

    def setUp(self):
        dates = pd.date_range("2026-01-01", periods=10, freq="1D")
        self.dates = dates
        # 3 overlapping events:
        # event 0: days 0 to 2
        # event 1: days 1 to 3
        # event 2: days 2 to 4
        self.t1 = pd.Series([dates[2], dates[3], dates[4]], index=[dates[0], dates[1], dates[2]])
        self.close = pd.Series(np.linspace(100, 110, 10), index=dates)

    def test_concurrency_and_uniqueness(self):
        co_events = num_co_events(self.dates, self.t1)
        # On day 2 (dates[2]), all 3 events are active -> concurrency should be 3
        self.assertEqual(co_events.loc[self.dates[2]], 3)
        # On day 0 (dates[0]), only event 0 is active -> concurrency should be 1
        self.assertEqual(co_events.loc[self.dates[0]], 1)
        
        tw = sample_tw(self.t1, co_events)
        self.assertEqual(len(tw), 3)
        self.assertTrue((tw > 0).all() and (tw <= 1.0).all())

    def test_return_attribution_and_decay(self):
        co_events = num_co_events(self.dates, self.t1)
        ret_weights = sample_return_attribution(self.t1, co_events, self.close)
        # Sum of normalized weights must equal number of observations (3)
        self.assertAlmostEqual(ret_weights.sum(), 3.0, places=4)
        
        tw = sample_tw(self.t1, co_events)
        decay = get_time_decay(tw, clf_last_w=0.5)
        self.assertEqual(len(decay), 3)
        # Newer event should have higher or equal weight than older event
        self.assertGreaterEqual(decay.iloc[-1], decay.iloc[0])

    def test_sequential_bootstrap(self):
        ind_m = get_indicator_matrix(self.dates, self.t1)
        self.assertEqual(ind_m.shape, (10, 3))
        
        sampled_indices = seq_bootstrap(ind_m, sample_length=3, random_state=42)
        self.assertEqual(len(sampled_indices), 3)
        self.assertTrue(all(idx in [0, 1, 2] for idx in sampled_indices))


if __name__ == '__main__':
    unittest.main()