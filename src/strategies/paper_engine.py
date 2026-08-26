"""
Unified Live Multi-Strategy Paper Trading Engine
"""

import asyncio
import logging
from typing import List, Dict, Any
from src.collectors.config import GLOBAL_CONFIG
from src.risk.circuit_breaker import RiskGuardian, RiskLimits
from src.execution.hyperliquid_oms import HyperliquidOMS
from src.execution.polymarket_oms import PolymarketOMS
from src.strategies.cascade_momentum import CascadeMomentumStrategy
from src.strategies.kalman_stat_arb import KalmanStatArbStrategy
from src.collectors.hyperliquid_ws import HyperliquidLiveCollector

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(name)s: %(message)s')
logger = logging.getLogger("PaperEngine")


class LivePaperTradingEngine:
    """
    Executes multiple strategies in real-time against live WebSocket order books with simulated fills and risk management.
    """
    def __init__(
        self,
        symbols: List[str] = ["BTC", "ETH", "SOL"],
        initial_capital: float = 25000.0
    ):
        self.symbols = symbols
        self.guardian = RiskGuardian(initial_capital=initial_capital, limits=RiskLimits())
        self.hl_oms = HyperliquidOMS(risk_guardian=self.guardian, paper_trading=True)
        self.poly_oms = PolymarketOMS(paper_trading=True)
        
        # Initialize Strategies
        self.cascade_strats = {
            s: CascadeMomentumStrategy(symbol=s, oms=self.hl_oms, ofi_threshold=3.0)
            for s in symbols
        }
        self.stat_arb = KalmanStatArbStrategy(symbol_y="SOL", symbol_x="ETH", oms=self.hl_oms)
        
        # Collector
        self.collector = HyperliquidLiveCollector(
            symbols=symbols,
            config=GLOBAL_CONFIG,
            dollar_bar_threshold=50000.0
        )

    def log_portfolio_status(self):
        """Prints live portfolio equity, active positions, and open orders."""
        logger.info(f"📊 [PORTFOLIO] Peak Equity:  | Positions: {self.hl_oms.positions} | Orders Filled: {len(self.hl_oms.orders)}")

    async def start(self):
        logger.info(f"🚀 Launching Live Paper Trading Engine on {self.symbols} with  capital...")
        # Start background collector
        task = asyncio.create_task(self.collector.start())
        return task

    async def stop(self):
        logger.info("Stopping Live Paper Engine...")
        await self.collector.stop()
        self.log_portfolio_status()