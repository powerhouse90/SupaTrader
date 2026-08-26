"""
Hyperliquid Live WebSocket Collector & Real-Time Feature Streamer
"""

import asyncio
import json
import logging
import time
from typing import List, Dict, Any, Optional, Callable
import websockets
from src.collectors.config import GLOBAL_CONFIG, CollectorConfig
from src.collectors.storage import AsyncParquetWriter
from src.features.bars import StandardBarBuilder, RunsBarBuilder, Bar
from src.features.order_flow import StreamingLevel1OFI

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger("HyperliquidWS")


class HyperliquidLiveCollector:
    """
    Asynchronous WebSocket collector streaming real-time Hyperliquid market data.
    - Persists raw trades and L2 books to Parquet on D: drive.
    - Builds real-time Dollar Bars and Runs Bars on the fly.
    - Computes real-time Order Flow Imbalance (OFI).
    """
    def __init__(
        self,
        symbols: List[str],
        config: CollectorConfig = GLOBAL_CONFIG,
        dollar_bar_threshold: float = 100000.0, #  per dollar bar
        on_bar_callback: Optional[Callable[[Bar], None]] = None
    ):
        self.symbols = [s.upper() for s in symbols]
        self.config = config
        self.dollar_bar_threshold = dollar_bar_threshold
        self.on_bar_callback = on_bar_callback
        self.is_running = False

        # Ingestion storage writers per symbol
        self.trade_writers: Dict[str, AsyncParquetWriter] = {
            s: AsyncParquetWriter("trades", s, config) for s in self.symbols
        }
        self.l2_writers: Dict[str, AsyncParquetWriter] = {
            s: AsyncParquetWriter("l2_book", s, config) for s in self.symbols
        }
        self.dollar_bar_writers: Dict[str, AsyncParquetWriter] = {
            s: AsyncParquetWriter("dollar_bars", s, config) for s in self.symbols
        }

        # Real-time Bar Builders
        self.dollar_builders: Dict[str, StandardBarBuilder] = {
            s: StandardBarBuilder(s, threshold=dollar_bar_threshold, metric="dollar")
            for s in self.symbols
        }
        self.runs_builders: Dict[str, RunsBarBuilder] = {
            s: RunsBarBuilder(s, expected_t_init=50.0, metric="dollar")
            for s in self.symbols
        }

        # Real-time OFI Calculators
        self.ofi_calculators: Dict[str, StreamingLevel1OFI] = {
            s: StreamingLevel1OFI() for s in self.symbols
        }

    async def start(self):
        """Starts the collector with auto-reconnection."""
        self.is_running = True
        backoff = 1.0

        while self.is_running:
            try:
                logger.info(f"Connecting to Hyperliquid WebSocket: {self.config.hl_mainnet_ws}")
                async with websockets.connect(
                    self.config.hl_mainnet_ws,
                    ping_interval=20,
                    ping_timeout=10,
                    max_size=10 * 1024 * 1024
                ) as ws:
                    logger.info(f"Connected to Hyperliquid. Subscribing to symbols: {self.symbols}")
                    await self._subscribe(ws)
                    backoff = 1.0  # Reset backoff on successful connection

                    while self.is_running:
                        msg = await ws.recv()
                        await self._handle_message(msg)

            except (websockets.ConnectionClosed, Exception) as e:
                if not self.is_running:
                    break
                logger.warning(f"WebSocket disconnected: {e}. Reconnecting in {backoff:.1f}s...")
                await asyncio.sleep(backoff)
                backoff = min(30.0, backoff * 1.5)

    async def stop(self):
        """Gracefully stops the collector and flushes all storage buffers."""
        logger.info("Stopping Hyperliquid Collector...")
        self.is_running = False
        # Flush all writers
        for writer in self.trade_writers.values():
            await writer.flush()
        for writer in self.l2_writers.values():
            await writer.flush()
        for writer in self.dollar_bar_writers.values():
            await writer.flush()
        logger.info("All buffers successfully flushed to disk.")

    async def _subscribe(self, ws):
        """Subscribes to trades and L2 books for all target symbols."""
        for symbol in self.symbols:
            # Subscribe to Trades
            trade_sub = {
                "method": "subscribe",
                "subscription": {"type": "trades", "coin": symbol}
            }
            await ws.send(json.dumps(trade_sub))

            # Subscribe to L2 Book
            l2_sub = {
                "method": "subscribe",
                "subscription": {"type": "l2Book", "coin": symbol}
            }
            await ws.send(json.dumps(l2_sub))

    async def _handle_message(self, raw_msg: str):
        """Processes incoming WebSocket message."""
        try:
            data = json.loads(raw_msg)
            channel = data.get("channel")

            if channel == "trades":
                trades_payload = data.get("data", [])
                for t in trades_payload:
                    coin = t.get("coin")
                    if coin in self.symbols:
                        await self._process_trade(coin, t)

            elif channel == "l2Book":
                book_payload = data.get("data", {})
                coin = book_payload.get("coin")
                if coin in self.symbols:
                    await self._process_l2_book(coin, book_payload)

        except Exception as e:
            logger.error(f"Error handling message: {e}")

    async def _process_trade(self, symbol: str, trade_dict: Dict[str, Any]):
        """Ingests raw trade, writes to storage, and feeds bar builders."""
        px = float(trade_dict.get("px", 0.0))
        sz = float(trade_dict.get("sz", 0.0))
        side_str = trade_dict.get("side", "B")
        side = 1 if side_str == "B" else -1
        ts = int(trade_dict.get("time", int(time.time() * 1000)))

        # 1. Save raw trade record
        record = {
            "timestamp": ts,
            "symbol": symbol,
            "price": px,
            "volume": sz,
            "dollar_volume": px * sz,
            "side": side,
            "trade_id": trade_dict.get("hash", "")
        }
        await self.trade_writers[symbol].add_record(record)

        # 2. Feed Dollar Bar Builder
        bar = self.dollar_builders[symbol].process_tick(ts, px, sz, side)
        if bar:
            logger.info(f"âš¡ [DOLLAR BAR] {symbol} | Close:  | Vol: {bar.volume:,.2f} | VWAP: ")
            await self.dollar_bar_writers[symbol].add_record(bar.to_dict())
            if self.on_bar_callback:
                self.on_bar_callback(bar)

        # 3. Feed Runs Bar Builder
        runs_bar = self.runs_builders[symbol].process_tick(ts, px, sz, side)
        if runs_bar:
            logger.info(f"ðŸ”¥ [RUNS BAR] {symbol} | Close:  | BuyVol: {runs_bar.buy_volume:,.2f} | SellVol: {runs_bar.sell_volume:,.2f}")

    async def _process_l2_book(self, symbol: str, book_dict: Dict[str, Any]):
        """Ingests L2 book snapshot, saves to storage, and calculates OFI."""
        ts = int(book_dict.get("time", int(time.time() * 1000)))
        levels = book_dict.get("levels", [[], []])
        bids = levels[0]
        asks = levels[1]

        if not bids or not asks:
            return

        best_bid_px = float(bids[0].get("px", 0.0))
        best_bid_sz = float(bids[0].get("sz", 0.0))
        best_ask_px = float(asks[0].get("px", 0.0))
        best_ask_sz = float(asks[0].get("sz", 0.0))

        # Save L2 snapshot
        l2_record = {
            "timestamp": ts,
            "symbol": symbol,
            "best_bid_px": best_bid_px,
            "best_bid_sz": best_bid_sz,
            "best_ask_px": best_ask_px,
            "best_ask_sz": best_ask_sz,
            "spread": best_ask_px - best_bid_px,
            "mid_price": 0.5 * (best_bid_px + best_ask_px)
        }
        await self.l2_writers[symbol].add_record(l2_record)

        # Compute real-time Level-1 OFI
        ofi = self.ofi_calculators[symbol].update(
            best_bid_price=best_bid_px,
            best_bid_size=best_bid_sz,
            best_ask_price=best_ask_px,
            best_ask_size=best_ask_sz
        )