"""
Unit and Property Tests for Book 1 Chapter 2 (Runs Bars)
"""

import unittest
from src.features.bars import RunsBarBuilder


class TestB1CH2Runs(unittest.TestCase):

    def test_runs_bar_builder(self):
        builder = RunsBarBuilder(symbol="SOL-PERP", expected_t_init=5.0, metric="tick")
        
        # 10 buy ticks in a row -> should trigger runs bar
        bars = []
        for i in range(15):
            b = builder.process_tick(timestamp=1000 + i * 100, price=100.0 + i, volume=10.0, side=1)
            if b:
                bars.append(b)
                
        self.assertGreater(len(bars), 0)
        self.assertEqual(bars[0].bar_type, "runs_tick")


if __name__ == '__main__':
    unittest.main()