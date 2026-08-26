"""
SupaTrader Live End-to-End Demonstration Script
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import asyncio
import time
import logging
from src.collectors.config import GLOBAL_CONFIG
from src.collectors.hyperliquid_ws import HyperliquidLiveCollector
from src.features.ring_buffer import StreamingFeatureBuffer
from src.risk.circuit_breaker import RiskGuardian, RiskLimits
from src.execution.hyperliquid_oms import HyperliquidOMS
from src.strategies.cascade_momentum import CascadeMomentumStrategy
from src.strategies.kalman_stat_arb import KalmanStatArbStrategy
from src.engine.drift import FeatureDriftDetector

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(name)s: %(message)s')
logger = logging.getLogger("SupaTraderDemo")


async def run_live_demonstration(duration_seconds: int = 12):
    logger.info("=" * 70)
    logger.info("SUPATRADER AUTONOMOUS QUANTITATIVE HARNESS DEMO")
    logger.info(f"Storage Directory: {GLOBAL_CONFIG.storage_root}")
    logger.info("=" * 70)

    # 1. Initialize Risk Guardian & OMS
    guardian = RiskGuardian(initial_capital=50000.0, limits=RiskLimits(max_daily_drawdown_pct=0.05, max_total_leverage=3.0))
    oms = HyperliquidOMS(risk_guardian=guardian, paper_trading=True)

    # 2. Live Collector
    collector = HyperliquidLiveCollector(
        symbols=["BTC", "ETH", "SOL"],
        dollar_bar_threshold=35000.0
    )

    logger.info("Connecting to Hyperliquid Live WebSocket and streaming live market data...")
    task = asyncio.create_task(collector.start())

    start_time = time.time()
    while (time.time() - start_time) < duration_seconds:
        await asyncio.sleep(2)
        logger.info(f"[STATUS] Peak Capital:  | Open Positions: {oms.positions} | Total Orders Processed: {len(oms.orders)}")

    logger.info("Stopping Live Collector and flushing all buffers to D: drive...")
    await collector.stop()
    try:
        await task
    except asyncio.CancelledError:
        pass

    logger.info("=" * 70)
    logger.info("DEMO COMPLETE: All Parquet partitions written to D:\\SupaTrader_Data")
    logger.info(f"Final Orders Executed: {len(oms.orders)}")
    logger.info("=" * 70)


if __name__ == "__main__":
    asyncio.run(run_live_demonstration(duration_seconds=10))