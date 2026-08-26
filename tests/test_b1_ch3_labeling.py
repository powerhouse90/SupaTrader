"""
Unit and Property Tests for Book 1 Chapter 3 (Labeling & Meta-Labeling)
"""

import unittest
import pandas as pd
import numpy as np
from src.labeling.volatility import get_daily_vol
from src.labeling.triple_barrier import add_vertical_barrier, get_events
from src.labeling.meta_labeling import get_bins, drop_underpopulated_labels


class TestB1CH3Labeling(unittest.TestCase):

    def setUp(self):
        dates = pd.date_range("2026-01-01", periods=200, freq="1h")
        # Deterministic price path:
        # starts at 100, goes to 110 at t=10, down to 90 at t=20, etc.
        prices = 100.0 + 10.0 * np.sin(np.linspace(0, 4 * np.pi, 200))
        self.close = pd.Series(prices, index=dates)
        self.target = pd.Series(0.02, index=dates)  # 2% volatility

    def test_daily_volatility(self):
        vol = get_daily_vol(self.close, span=20)
        self.assertEqual(len(vol), len(self.close))
        self.assertTrue((vol > 0).all())

    def test_vertical_barrier(self):
        t_events = self.close.index[:10]
        v_barrier = add_vertical_barrier(t_events, self.close, time_delta=pd.Timedelta(hours=5))
        self.assertEqual(len(v_barrier), len(t_events))
        # Each vertical barrier must be 5 hours after event
        for t0, t1 in v_barrier.items():
            self.assertEqual(t1 - t0, pd.Timedelta(hours=5))

    def test_triple_barrier_profit_hit(self):
        # Event at t=0 where price is 100, increases to 105
        t_events = self.close.index[:1]
        v_barrier = add_vertical_barrier(t_events, self.close, time_delta=pd.Timedelta(hours=20))
        
        # pt = 1.0 * 0.02 (2% profit target = 102.0), sl = 2.0 * 0.02 (4% stop loss = 96.0)
        events = get_events(
            close=self.close,
            t_events=t_events,
            pt_sl=(1.0, 2.0),
            target=self.target,
            vertical_barrier=v_barrier,
            side=pd.Series(1.0, index=t_events)
        )
        
        bins = get_bins(events, self.close)
        self.assertEqual(len(bins), 1)
        # Should be a win (meta-label 1) because price rose to 102+ before falling to 96
        self.assertEqual(bins.iloc[0]['bin'], 1)
        self.assertGreater(bins.iloc[0]['ret'], 0)

    def test_meta_labeling_short_side(self):
        # Short trade when price is rising should result in meta-label 0 (loss)
        t_events = self.close.index[:1]
        v_barrier = add_vertical_barrier(t_events, self.close, time_delta=pd.Timedelta(hours=20))
        
        events = get_events(
            close=self.close,
            t_events=t_events,
            pt_sl=(1.0, 1.0),
            target=self.target,
            vertical_barrier=v_barrier,
            side=pd.Series(-1.0, index=t_events)  # Short
        )
        
        bins = get_bins(events, self.close)
        self.assertEqual(bins.iloc[0]['bin'], 0)  # Loss for short

    def test_drop_underpopulated(self):
        df = pd.DataFrame({
            'bin': [1] * 95 + [0] * 5 + [-1] * 1
        })
        filtered = drop_underpopulated_labels(df, min_pct=0.04)
        self.assertNotIn(-1, filtered['bin'].values)


if __name__ == '__main__':
    unittest.main()