"""
Comprehensive Integration Tests for SupaTrader Full Harness (Layers 1 through 7)
"""

import unittest
import pandas as pd
import numpy as np
from src.collectors.db import DataLakeQueryEngine
from src.features.ring_buffer import StreamingFeatureBuffer
from src.models.pipeline import DualLayerModelPipeline
from src.risk.circuit_breaker import RiskGuardian, RiskLimits
from src.execution.hyperliquid_oms import HyperliquidOMS
from src.execution.polymarket_oms import PolymarketOMS
from src.strategies.cascade_momentum import CascadeMomentumStrategy
from src.strategies.kalman_stat_arb import KalmanStatArbStrategy
from src.strategies.lead_lag_arb import CrossMarketLeadLagStrategy
from src.engine.drift import FeatureDriftDetector
from src.engine.retraining import WalkForwardRetrainer


class TestFullHarnessLayers(unittest.TestCase):

    def test_layer1_duckdb_lake(self):
        engine = DataLakeQueryEngine()
        res = engine.query_trades("BTC", limit=5)
        self.assertIsInstance(res, pd.DataFrame)

    def test_layer2_streaming_ring_buffer(self):
        buf = StreamingFeatureBuffer("BTC", max_bars=100)
        buf.update_l2(best_bid_px=100.0, best_bid_sz=5.0, best_ask_px=100.1, best_ask_sz=4.0)
        snap = buf.get_feature_snapshot()
        self.assertIn("mid_price", snap)
        self.assertIn("ofi", snap)

    def test_layer3_model_pipeline(self):
        np.random.seed(42)
        X = pd.DataFrame({"f1": np.random.randn(100), "f2": np.random.randn(100)})
        y_pri = pd.Series(np.where(X["f1"] > 0, 1, -1))
        y_meta = pd.Series(np.where(X["f2"] > 0, 1, 0))
        
        pipe = DualLayerModelPipeline()
        pipe.fit(X, y_pri, y_meta)
        
        decision = pipe.predict_trade(X.iloc[[0]])
        self.assertIn("side", decision)
        self.assertIn("meta_prob", decision)
        self.assertIn("bet_size", decision)

    def test_layer4_risk_guardian(self):
        guardian = RiskGuardian(initial_capital=10000.0, limits=RiskLimits(max_daily_drawdown_pct=0.05, max_single_position_pct=0.40, max_total_leverage=2.0))
        # Valid order ($3000 <= 40% of $10000)
        v1 = guardian.validate_order("BTC", requested_notional=3000.0, current_positions_notional=0.0)
        self.assertTrue(v1["allowed"])
        
        # Excessive leverage order
        v2 = guardian.validate_order("BTC", requested_notional=25000.0, current_positions_notional=0.0)
        self.assertFalse(v2["allowed"])
        
        # Trigger drawdown circuit breaker
        guardian.update_equity(9400.0) # 6% drawdown
        self.assertTrue(guardian.is_halted)

    def test_layer5_and_6_oms_and_strategies(self):
        guardian = RiskGuardian(initial_capital=20000.0)
        hl_oms = HyperliquidOMS(risk_guardian=guardian, paper_trading=True)
        poly_oms = PolymarketOMS(paper_trading=True)
        
        # Cascade strategy test
        strat_cascade = CascadeMomentumStrategy("BTC", hl_oms, branching_threshold=0.5, ofi_threshold=1.0)
        strat_cascade.on_trade(timestamp_ms=1000, price=100.0, volume=1.0, side=1)
        res = strat_cascade.on_l2_update(mid_price=100.0, ofi=5.0)
        self.assertIsNotNone(res)
        
        # Lead-lag strategy test
        strat_lead_lag = CrossMarketLeadLagStrategy("BTC", "token_123", poly_oms, move_threshold_pct=0.01)
        strat_lead_lag.on_perp_price(100.0)
        res_arb = strat_lead_lag.on_perp_price(102.0)
        self.assertIsNotNone(res_arb)
        self.assertEqual(res_arb["action"], "LEAD_LAG_BUY")

    def test_layer7_drift_and_retraining(self):
        detector = FeatureDriftDetector(p_val_threshold=0.01)
        baseline = np.random.normal(0, 1, 500)
        detector.set_reference("ofi", baseline)
        
        in_dist = np.random.normal(0, 1, 100)
        res_in = detector.test_drift("ofi", in_dist)
        self.assertFalse(res_in["drift_detected"])
        
        drift_sample = np.random.normal(5, 1, 100)
        res_drift = detector.test_drift("ofi", drift_sample)
        self.assertTrue(res_drift["drift_detected"])


if __name__ == '__main__':
    unittest.main()