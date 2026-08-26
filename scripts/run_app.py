"""
SupaTrader Complete Application Runner
Starts both the 24/7 autonomous trading engine and the localhost web dashboard.
"""

import sys
import argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import asyncio
import logging
from aiohttp import web
from src.daemon.service import ProductionTradingService
from src.dashboard.server import LocalhostDashboard

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(name)s: %(message)s')
logger = logging.getLogger("AppRunner")


async def main(port: int = 8000):
    logger.info("=" * 70)
    logger.info("🚀 STARTING SUPATRADER QUANTITATIVE ENGINE & LOCALHOST DASHBOARD")
    logger.info("=" * 70)

    # 1. Initialize Trading Service
    service = ProductionTradingService(symbols=["BTC", "ETH", "SOL"], enable_polymarket=True)
    
    # 2. Initialize Dashboard with direct reference to live trading service
    dashboard = LocalhostDashboard(service=service, host="127.0.0.1", port=port)

    # 3. Launch Web Server with Port Conflict Handling
    runner = web.AppRunner(dashboard.app)
    await runner.setup()
    
    target_port = port
    try:
        site = web.TCPSite(runner, dashboard.host, target_port)
        await site.start()
    except OSError:
        target_port = 8080
        logger.warning(f"⚠️ Port {port} in use. Falling back to port {target_port}...")
        site = web.TCPSite(runner, dashboard.host, target_port)
        await site.start()

    logger.info(f"🟢 Dashboard is LIVE at: http://127.0.0.1:{target_port}")
    
    # 4. Start Live Trading Service Loop
    await service.start()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SupaTrader Live App Runner")
    parser.add_argument("--port", type=int, default=8000, help="Localhost dashboard port")
    args = parser.parse_args()

    try:
        asyncio.run(main(port=args.port))
    except KeyboardInterrupt:
        logger.info("Shutdown complete.")
