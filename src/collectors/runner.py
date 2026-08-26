"""
Multi-Market Ingestion Service Runner
Launches parallel live collectors for Hyperliquid Perps and Polymarket CLOB.
"""

import asyncio
import argparse
import signal
import logging
from src.collectors.hyperliquid_ws import HyperliquidLiveCollector
from src.collectors.polymarket_ws import PolymarketLiveCollector
from src.collectors.config import GLOBAL_CONFIG

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(name)s: %(message)s')
logger = logging.getLogger("DataRunner")


async def run_collectors(symbols, enable_polymarket=True):
    logger.info(f"🚀 Initializing SupaTrader Ingestion Engine on storage: {GLOBAL_CONFIG.storage_root}")
    
    # 1. Initialize Hyperliquid Collector
    hl_collector = HyperliquidLiveCollector(
        symbols=symbols,
        config=GLOBAL_CONFIG,
        dollar_bar_threshold=50000.0
    )
    
    tasks = [asyncio.create_task(hl_collector.start())]
    
    # 2. Optionally Initialize Polymarket Collector
    poly_collector = None
    if enable_polymarket:
        poly_collector = PolymarketLiveCollector(config=GLOBAL_CONFIG, max_markets=10)
        tasks.append(asyncio.create_task(poly_collector.start()))

    logger.info(f"Streaming live ticks & building bars for {symbols} (Hyperliquid) & Top 10 Markets (Polymarket)...")
    logger.info("Press Ctrl+C to stop.")

    try:
        await asyncio.gather(*tasks)
    except (asyncio.CancelledError, KeyboardInterrupt):
        logger.info("Shutdown signal received.")
    finally:
        logger.info("Flushing buffers to disk...")
        await hl_collector.stop()
        if poly_collector:
            await poly_collector.stop()
        logger.info("Clean shutdown complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SupaTrader Live Ingestion Service")
    parser.add_argument("--symbols", nargs="+", default=["BTC", "ETH", "SOL"], help="Hyperliquid perp symbols")
    parser.add_argument("--polymarket", action="store_true", default=True, help="Enable Polymarket collector")
    args = parser.parse_args()

    try:
        asyncio.run(run_collectors(args.symbols, args.polymarket))
    except KeyboardInterrupt:
        pass