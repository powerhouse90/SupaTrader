"""
Unit Tests for SupaTrader Daemon, Memory Optimizer & Status Reporter
"""

import unittest
from pathlib import Path
from src.daemon.memory import MemoryOptimizer
from src.daemon.status import DaemonStatusReporter


class TestDaemon(unittest.TestCase):

    def test_memory_optimizer_and_bounds(self):
        opt = MemoryOptimizer(max_ram_mb=300.0)
        rss = opt.get_memory_usage_mb()
        self.assertGreater(rss, 0.0)
        self.assertLess(rss, 500.0) # Active python test process should be well under 500MB
        
        metrics = opt.check_and_clean()
        self.assertIn("rss_mb", metrics)
        self.assertTrue(metrics["within_bounds"])

    def test_status_reporter(self):
        test_file = Path("D:/SupaTrader_Data/test_status.json")
        reporter = DaemonStatusReporter(status_file=test_file)
        
        reporter.update_status(
            ram_mb=85.5,
            connected_symbols=["BTC", "ETH"],
            orders_executed=12,
            peak_equity=50000.0,
            is_halted=False
        )
        
        read_back = reporter.read_status()
        self.assertEqual(read_back["status"], "HEALTHY")
        self.assertEqual(read_back["ram_usage_mb"], 85.5)
        self.assertEqual(read_back["orders_executed"], 12)
        
        if test_file.exists():
            test_file.unlink()


if __name__ == '__main__':
    unittest.main()