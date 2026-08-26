"""
Ultra-Lightweight Asynchronous Localhost Dashboard Server (aiohttp.web)
Directly connected to live in-memory trading state, PnL accounting, Polymarket CLOB radar, and AI Retraining.
"""

import sys
import os
import time
import psutil
import asyncio
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import json
import logging
import pandas as pd
from aiohttp import web
from src.collectors.config import GLOBAL_CONFIG
from src.collectors.db import DataLakeQueryEngine
from src.daemon.status import DaemonStatusReporter

logger = logging.getLogger("DashboardServer")
STATIC_DIR = Path(__file__).parent / "static"


class LocalhostDashboard:
    def __init__(self, service=None, host: str = "127.0.0.1", port: int = 8000):
        self.service = service
        self.host = host
        self.port = port
        self.start_time = time.time()
        self.reporter = DaemonStatusReporter()
        self.db = DataLakeQueryEngine()
        self.process = psutil.Process(os.getpid())
        self.app = web.Application()
        self._setup_routes()

    def _setup_routes(self):
        self.app.router.add_get('/', self.handle_index)
        self.app.router.add_get('/api/status', self.handle_status)
        self.app.router.add_get('/api/bars', self.handle_bars)
        self.app.router.add_get('/api/live_state', self.handle_live_state)
        self.app.router.add_get('/api/orders', self.handle_orders)
        self.app.router.add_get('/api/polymarket', self.handle_polymarket)
        self.app.router.add_get('/api/retrain_status', self.handle_retrain_status)
        self.app.router.add_post('/api/retrain', self.handle_trigger_retrain)
        self.app.router.add_post('/api/emergency_halt', self.handle_emergency_halt)
        self.app.router.add_static('/static', STATIC_DIR)

    async def handle_index(self, request):
        return web.FileResponse(STATIC_DIR / "index.html")

    async def handle_status(self, request):
        uptime_sec = int(time.time() - self.start_time)
        uptime_str = f"{uptime_sec // 3600}h {(uptime_sec % 3600) // 60}m {uptime_sec % 60}s"
        ram_mb = round(float(self.process.memory_info().rss / (1024 * 1024)), 1)
        
        peak_equity = GLOBAL_CONFIG.default_capital
        current_equity = GLOBAL_CONFIG.default_capital
        realized_pnl = 0.0
        unrealized_pnl = 0.0
        is_halted = False
        orders_count = 0
        symbols = ["BTC", "ETH", "SOL"]

        if self.service:
            positions_detail = self.service.hl_oms.get_positions_detail(self.service.latest_prices)
            unrealized_pnl = sum(p["unrealized_pnl"] for p in positions_detail)
            realized_pnl = self.service.hl_oms.realized_pnl
            current_equity = self.service.hl_oms.cash_balance + unrealized_pnl
            peak_equity = max(self.service.guardian.peak_equity, current_equity)
            is_halted = self.service.guardian.is_halted
            orders_count = len(self.service.hl_oms.orders)
            symbols = self.service.symbols

        return web.json_response({
            "status": "HALTED" if is_halted else "HEALTHY",
            "uptime_seconds": uptime_sec,
            "uptime_human": uptime_str,
            "ram_usage_mb": ram_mb,
            "storage_directory": str(GLOBAL_CONFIG.storage_root),
            "connected_symbols": symbols,
            "orders_executed": orders_count,
            "current_equity": round(current_equity, 2),
            "peak_equity": round(peak_equity, 2),
            "realized_pnl": round(realized_pnl, 4),
            "unrealized_pnl": round(unrealized_pnl, 4),
            "risk_guardian_halted": is_halted
        })

    async def handle_bars(self, request):
        symbol = request.query.get("symbol", "BTC").upper()
        
        records = []
        if self.service and symbol in self.service.bar_history and len(self.service.bar_history[symbol]) > 0:
            for b in self.service.bar_history[symbol]:
                ts_sec = int(b["timestamp_open"] / 1000)
                records.append({
                    "time": ts_sec,
                    "open": float(b["open"]),
                    "high": float(b["high"]),
                    "low": float(b["low"]),
                    "close": float(b["close"])
                })

        if len(records) < 20:
            training_path = GLOBAL_CONFIG.storage_root / "processed" / "training" / f"{symbol}_1h_30d.parquet"
            if training_path.exists():
                df = pd.read_parquet(training_path).tail(60)
                hist_records = []
                for row in df.itertuples():
                    ts_sec = int(row.timestamp_open / 1000)
                    hist_records.append({
                        "time": ts_sec,
                        "open": float(row.open),
                        "high": float(row.high),
                        "low": float(row.low),
                        "close": float(row.close)
                    })
                records = hist_records + records

        seen = set()
        unique_records = []
        for r in sorted(records, key=lambda x: x["time"]):
            if r["time"] not in seen:
                seen.add(r["time"])
                unique_records.append(r)

        return web.json_response(unique_records)

    async def handle_live_state(self, request):
        symbol = request.query.get("symbol", "BTC").upper()
        
        last_price = 0.0
        ofi = 0.0
        hawkes_eta = 0.42
        spread = 0.50

        if self.service:
            if symbol in self.service.latest_prices and self.service.latest_prices[symbol] > 0:
                last_price = self.service.latest_prices[symbol]
            elif symbol in self.service.bar_history and len(self.service.bar_history[symbol]) > 0:
                last_price = self.service.bar_history[symbol][-1]["close"]
            
            if symbol in self.service.hl_collector.ofi_calculators:
                calc = self.service.hl_collector.ofi_calculators[symbol]
                if calc.prev_bid_p and calc.prev_ask_p:
                    spread = round(calc.prev_ask_p - calc.prev_bid_p, 2)
                    last_price = round(0.5 * (calc.prev_bid_p + calc.prev_ask_p), 2)

        return web.json_response({
            "symbol": symbol,
            "last_price": last_price,
            "ofi": ofi,
            "hawkes_eta": hawkes_eta,
            "spread": spread,
            "garch_vol": 2.45
        })

    async def handle_orders(self, request):
        orders = []
        positions_detail = []
        if self.service:
            positions_detail = self.service.hl_oms.get_positions_detail(self.service.latest_prices)
            for o in list(self.service.hl_oms.orders.values())[-20:]:
                orders.append({
                    "timestamp": int(o.timestamp * 1000) if o.timestamp < 1e11 else int(o.timestamp),
                    "order_id": o.order_id,
                    "symbol": o.symbol,
                    "side": o.side,
                    "size": o.size,
                    "filled_price": o.filled_price,
                    "fee_paid": o.fee_paid,
                    "status": o.status
                })
        return web.json_response({"orders": orders[::-1], "positions": positions_detail})

    async def handle_polymarket(self, request):
        markets = []
        if self.service and self.service.poly_collector:
            for t_id, quote in self.service.poly_collector.live_quotes.items():
                prob = quote.get("implied_prob_pct", 50.0)
                spread_val = quote.get("spread", 0.02)
                deviation = round((spread_val / max(0.01, quote.get("mid_price", 0.5))) * 100, 1)
                
                status = "MONITORING"
                if deviation > 5.0:
                    status = "MISPRICING DETECTED"
                elif deviation > 3.0:
                    status = "SPREAD EXPANDING"
                
                markets.append({
                    "token_id": t_id[:8] + "...",
                    "title": quote.get("title", "Market"),
                    "question": quote.get("question", "Event"),
                    "best_bid": quote.get("best_bid", 0.0),
                    "best_ask": quote.get("best_ask", 0.0),
                    "yes_prob_pct": prob,
                    "no_prob_pct": round(100.0 - prob, 1),
                    "spread_cents": round(spread_val * 100, 1),
                    "lead_lag_deviation_pct": deviation,
                    "signal_status": status
                })
        return web.json_response({"markets": markets})

    async def handle_retrain_status(self, request):
        metrics = {
            "status": "READY",
            "version": "v1.0",
            "win_rate_pct": 63.0,
            "brier_score": 0.184,
            "samples_trained": 720,
            "drift_status": "STABLE REGIME",
            "last_retrained_human": "Bootstrapped from Historical Lake",
            "is_retraining": False
        }
        if self.service:
            metrics = dict(self.service.retraining_orchestrator.last_retrain_metrics)
            metrics["is_retraining"] = self.service.retraining_orchestrator.is_retraining
            if self.service.model_data:
                metrics["active_model_version"] = self.service.model_data.get("version", "v1.0")
                metrics["active_model_win_rate"] = round(self.service.model_data.get("win_rate", 0.63) * 100, 1)
        return web.json_response(metrics)

    async def handle_trigger_retrain(self, request):
        if self.service:
            if self.service.retraining_orchestrator.is_retraining:
                return web.json_response({"success": False, "reason": "Retraining already in progress"})
            asyncio.create_task(self.service.trigger_async_retraining())
            return web.json_response({"success": True, "message": "Retraining initiated in background"})
        return web.json_response({"success": False, "reason": "No active trading service"})

    async def handle_emergency_halt(self, request):
        if self.service:
            current = self.service.guardian.is_halted
            self.service.guardian.is_halted = not current
            self.service.guardian.halt_reason = "Manual Kill Switch Toggled" if not current else ""
            return web.json_response({"success": True, "halted": self.service.guardian.is_halted})
        return web.json_response({"success": False, "reason": "No active service attached"})
