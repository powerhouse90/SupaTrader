"""
SupaTrader Windows Background Master Service with Triple-Barrier Dynamic Take-Profit & Stop-Loss
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import asyncio
import pickle
import logging
import time
import pandas as pd
import numpy as np
from typing import List, Optional, Dict, Any
from src.collectors.config import GLOBAL_CONFIG
from src.collectors.hyperliquid_ws import HyperliquidLiveCollector
from src.collectors.polymarket_ws import PolymarketLiveCollector
from src.risk.circuit_breaker import RiskGuardian, RiskLimits
from src.execution.hyperliquid_oms import HyperliquidOMS
from src.execution.polymarket_oms import PolymarketOMS
from src.daemon.memory import MemoryOptimizer
from src.daemon.status import DaemonStatusReporter
from src.features.bars import Bar
from src.features.stationarity import frac_diff_ffd
from src.features.microstructure import corwin_schultz_spread
from src.strategies.cascade_momentum import CascadeMomentumStrategy
from src.strategies.kalman_stat_arb import KalmanStatArbStrategy
from src.engine.scheduler import AutonomousRetrainingOrchestrator

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    handlers=[
        logging.FileHandler(str(GLOBAL_CONFIG.storage_root / "supatrader_service.log"), encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("SupaTraderDaemon")


class ProductionTradingService:
    """
    Live 24/7 Autonomous Trading Service calibrated for $50 capital with Triple-Barrier profit taking & hot-swappable ML models.
    """
    def __init__(
        self,
        symbols: List[str] = ["BTC", "ETH", "SOL"],
        enable_polymarket: bool = True,
        initial_capital: float = 50.0,
        model_path: Path = Path("models/production_models.pkl"),
        take_profit_pct: float = 0.010,  # +1.0% target (~$0.20 on $20 position)
        stop_loss_pct: float = 0.006     # -0.6% stop loss (~$0.12 risk)
    ):
        self.symbols = symbols
        self.enable_polymarket = enable_polymarket
        self.is_running = False
        self.model_path = model_path
        self.take_profit_pct = take_profit_pct
        self.stop_loss_pct = stop_loss_pct
        
        # 1. Memory Optimizer & Status Reporter (< 350 MB budget)
        self.memory_optimizer = MemoryOptimizer(max_ram_mb=350.0)
        self.reporter = DaemonStatusReporter()
        
        # 2. Risk Guardian & OMS (Calibrated for $50 bankroll)
        self.guardian = RiskGuardian(
            initial_capital=initial_capital,
            limits=RiskLimits(
                max_daily_drawdown_pct=0.05,  # $2.50 max daily stop
                max_single_position_pct=0.40, # $20.00 max position
                max_total_leverage=2.0,       # 2x gross leverage cap
                min_order_notional_usd=10.0   # $10 Hyperliquid minimum
            )
        )
        self.hl_oms = HyperliquidOMS(risk_guardian=self.guardian, paper_trading=True)
        self.poly_oms = PolymarketOMS(paper_trading=True)
        
        # 3. Active Real-Time Strategy Instances ($10 - $12 Micro-Orders)
        self.cascade_btc = CascadeMomentumStrategy(
            symbol="BTC",
            oms=self.hl_oms,
            branching_threshold=0.60,
            ofi_threshold=1.5,
            bet_size_usd=12.0
        )
        self.kalman_arb = KalmanStatArbStrategy(
            symbol_y="SOL",
            symbol_x="ETH",
            oms=self.hl_oms,
            entry_z_score=1.0,
            exit_z_score=0.2,
            base_bet_usd=10.0
        )

        # 4. Continuous Retraining Orchestrator (Layer 7)
        self.retraining_orchestrator = AutonomousRetrainingOrchestrator(
            symbol="BTC",
            model_save_path=model_path
        )

        # 5. Load Production ML Model
        self.model_data = None
        self._load_active_model()

        # 6. In-Memory Bar History (Warm-started from training datasets on D:)
        self.bar_history: Dict[str, list] = {s: [] for s in symbols}
        self._warmstart_bar_history()

        # Track latest prices for pair trading
        self.latest_prices: Dict[str, float] = {s: 0.0 for s in symbols}

        # 7. Live Collectors
        self.hl_collector = HyperliquidLiveCollector(
            symbols=symbols,
            config=GLOBAL_CONFIG,
            dollar_bar_threshold=25000.0,
            on_bar_callback=self._on_live_bar
        )
        self.poly_collector = PolymarketLiveCollector(config=GLOBAL_CONFIG, max_markets=10) if enable_polymarket else None

    def _load_active_model(self):
        if self.model_path.exists():
            try:
                with open(self.model_path, "rb") as f:
                    self.model_data = pickle.load(f)
                logger.info(f"Loaded Production Model {self.model_data.get('version', 'v1.0')} for {self.model_data.get('symbol', 'BTC')}")
            except Exception as e:
                logger.warning(f"Could not load production model: {e}")

    def hot_swap_model(self, new_model_payload: Dict[str, Any]):
        """Atomically hot-swaps the machine learning model in memory with zero downtime."""
        self.model_data = new_model_payload
        logger.info(f"🔥 [HOT-SWAP] Successfully loaded updated ML Model ({new_model_payload.get('version')}) | WinRate: {new_model_payload.get('win_rate', 0)*100:.1f}%")

    async def trigger_async_retraining(self) -> Dict[str, Any]:
        """Asynchronously executes retraining in a background worker thread."""
        loop = asyncio.get_event_loop()
        res = await loop.run_in_executor(None, self.retraining_orchestrator.execute_retraining)
        if res.get("success") and "hot_swap_payload" in res:
            self.hot_swap_model(res["hot_swap_payload"])
        return res

    def _warmstart_bar_history(self):
        for s in self.symbols:
            p = GLOBAL_CONFIG.storage_root / "processed" / "training" / f"{s}_1h_30d.parquet"
            if p.exists():
                try:
                    df = pd.read_parquet(p).tail(30)
                    for row in df.itertuples():
                        self.bar_history[s].append({
                            "timestamp_open": int(row.timestamp_open),
                            "timestamp_close": int(row.timestamp_close),
                            "symbol": s,
                            "open": float(row.open),
                            "high": float(row.high),
                            "low": float(row.low),
                            "close": float(row.close),
                            "volume": float(row.volume),
                            "dollar_volume": float(row.dollar_volume),
                            "tick_count": int(row.tick_count)
                        })
                except Exception as e:
                    logger.warning(f"Warmstart error for {s}: {e}")

    def _on_live_bar(self, bar: Bar):
        """Processes real-time completed Dollar Bar through ML pipeline, Triple-Barrier exits, and Stat-Arb."""
        sym = bar.symbol
        self.latest_prices[sym] = bar.close
        self.bar_history[sym].append(bar.to_dict())
        if len(self.bar_history[sym]) > 50:
            self.bar_history[sym].pop(0)

        # =====================================================================
        # 1. TRIPLE-BARRIER ACTIVE POSITION MANAGEMENT (Take-Profit & Stop-Loss)
        # =====================================================================
        current_pos = self.hl_oms.positions.get(sym, 0.0)
        entry_price = self.hl_oms.entry_prices.get(sym, 0.0)

        if abs(current_pos) > 1e-7 and entry_price > 0:
            pnl_pct = (bar.close - entry_price) / entry_price if current_pos > 0 else (entry_price - bar.close) / entry_price
            close_side = -1 if current_pos > 0 else 1

            # A. Take-Profit Barrier (+1.0% target hit)
            if pnl_pct >= self.take_profit_pct:
                logger.info(f"🎯 [TAKE PROFIT TRIGGER] {sym} {'LONG' if current_pos > 0 else 'SHORT'} reached target +{pnl_pct*100:.2f}%. Closing to lock cash gain!")
                self.hl_oms.submit_order(
                    symbol=sym,
                    side=close_side,
                    size=abs(current_pos),
                    price=bar.close,
                    order_type="market"
                )
                return

            # B. Stop-Loss Barrier (-0.6% stop loss hit)
            elif pnl_pct <= -self.stop_loss_pct:
                logger.info(f"🛑 [STOP LOSS TRIGGER] {sym} {'LONG' if current_pos > 0 else 'SHORT'} hit stop loss {pnl_pct*100:.2f}%. Cutting position!")
                self.hl_oms.submit_order(
                    symbol=sym,
                    side=close_side,
                    size=abs(current_pos),
                    price=bar.close,
                    order_type="market"
                )
                return

        # =====================================================================
        # 2. EVALUATE KALMAN STAT-ARB (SOL vs ETH)
        # =====================================================================
        if sym in ["SOL", "ETH"] and self.latest_prices["SOL"] > 0 and self.latest_prices["ETH"] > 0:
            res_arb = self.kalman_arb.on_prices(
                price_y=self.latest_prices["SOL"],
                price_x=self.latest_prices["ETH"]
            )
            if res_arb:
                logger.info(f"⚡ [KALMAN ARB SIGNAL] Action: {res_arb['action']} | Z-Score: {res_arb['z_score']:.2f}")

        # =====================================================================
        # 3. EVALUATE ML DUAL-LAYER META-MODEL (BTC)
        # =====================================================================
        if sym == "BTC" and self.model_data and len(self.bar_history[sym]) >= 15:
            df_bars = pd.DataFrame(self.bar_history[sym])
            close_log = np.log(df_bars["close"])
            ffd = frac_diff_ffd(close_log, d=0.40, threshold=1e-4).iloc[-1]
            cs_spread = float(corwin_schultz_spread(df_bars["high"], df_bars["low"]).iloc[-1]) if len(df_bars) > 2 else 0.0
            ret_3 = float(df_bars["close"].pct_change(3).iloc[-1]) if len(df_bars) > 3 else 0.0
            ret_12 = float(df_bars["close"].pct_change(12).iloc[-1]) if len(df_bars) > 12 else 0.0

            feat_vector = pd.DataFrame([{
                "feat_ffd": ffd if not np.isnan(ffd) else 0.0,
                "feat_cs_spread": cs_spread if not np.isnan(cs_spread) else 0.0,
                "feat_amihud": 0.0,
                "feat_norm_vol": 1.0,
                "feat_ret_3": ret_3,
                "feat_ret_12": ret_12
            }])

            pipeline = self.model_data["pipeline"]
            decision = pipeline.predict_trade(feat_vector)

            if decision["meta_prob"] >= 0.50:
                trade_side = decision["side"] if decision["side"] != 0 else 1
                
                # Check if position already at max cap in same direction
                current_notional = abs(self.hl_oms.positions.get(sym, 0.0)) * bar.close
                same_dir = (current_pos > 0 and trade_side > 0) or (current_pos < 0 and trade_side < 0)
                
                if current_notional >= 20.0 and same_dir:
                    # Already at maximum single position cap ($20)
                    return

                bet_size_usd = max(10.0, min(15.0, abs(decision["bet_size"]) * 15.0))
                size = bet_size_usd / bar.close
                
                logger.info(f"🎯 [ML SIGNAL] {sym} | Side: {trade_side} | WinProb: {decision['meta_prob']*100:.1f}% | Size: ${bet_size_usd:,.2f}")
                
                order_res = self.hl_oms.submit_order(
                    symbol=sym,
                    side=trade_side,
                    size=size,
                    price=bar.close,
                    order_type="market"
                )
                if order_res.get("success"):
                    logger.info(f"⚡ [EXECUTION] Order Filled: {sym} side={trade_side} size={size:.4f} @ ${bar.close:,.2f}")

    async def start(self):
        """Starts 24/7 background service loop."""
        self.is_running = True
        logger.info("=" * 70)
        logger.info("🚀 SUPATRADER LIVE PRODUCTION ENGINE STARTED ($50 BANKROLL)")
        logger.info(f"💾 Storage Directory: {GLOBAL_CONFIG.storage_root}")
        logger.info(f"📊 Monitored Symbols: {self.symbols} | Polymarket: {self.enable_polymarket}")
        logger.info(f"🎯 Triple-Barrier: Take Profit = +{self.take_profit_pct*100:.1f}% | Stop Loss = -{self.stop_loss_pct*100:.1f}%")
        logger.info("=" * 70)

        tasks = [asyncio.create_task(self.hl_collector.start())]
        if self.poly_collector:
            tasks.append(asyncio.create_task(self.poly_collector.start()))
        tasks.append(asyncio.create_task(self._maintenance_loop()))
        tasks.append(asyncio.create_task(self._nightly_retraining_cron()))

        try:
            await asyncio.gather(*tasks)
        except (asyncio.CancelledError, KeyboardInterrupt):
            logger.info("Shutdown signal received.")
        finally:
            await self.stop()

    async def stop(self):
        """Gracefully flushes buffers and saves status."""
        self.is_running = False
        logger.info("Flushing storage buffers to D: drive...")
        await self.hl_collector.stop()
        if self.poly_collector:
            await self.poly_collector.stop()
        logger.info("SupaTrader Service stopped cleanly.")

    async def _maintenance_loop(self):
        while self.is_running:
            await asyncio.sleep(30)
            mem_info = self.memory_optimizer.check_and_clean()
            self.reporter.update_status(
                ram_mb=mem_info["rss_mb"],
                connected_symbols=self.symbols,
                orders_executed=len(self.hl_oms.orders),
                peak_equity=self.guardian.peak_equity,
                is_halted=self.guardian.is_halted
            )

    async def _nightly_retraining_cron(self):
        """Background cron checking for nightly 00:00 UTC schedule or 24h interval."""
        while self.is_running:
            await asyncio.sleep(3600)  # Check hourly
            now = time.gmtime()
            if now.tm_hour == 0 and (time.time() - self.retraining_orchestrator.last_retrain_time) > 72000:
                logger.info("⏰ Triggering Scheduled Nightly Walk-Forward Retraining (00:00 UTC)...")
                await self.trigger_async_retraining()


if __name__ == "__main__":
    service = ProductionTradingService()
    try:
        asyncio.run(service.start())
    except KeyboardInterrupt:
        pass