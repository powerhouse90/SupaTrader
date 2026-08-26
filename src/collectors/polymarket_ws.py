"""
Polymarket CLOB Live WebSocket Collector & Direct Crypto/Macro Price Strike Event Discovery
"""

import asyncio
import json
import logging
import time
import re
from typing import List, Dict, Any, Optional
import aiohttp
import websockets
from src.collectors.config import GLOBAL_CONFIG, CollectorConfig
from src.collectors.storage import AsyncParquetWriter

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger("PolymarketWS")

# High-priority price-target and macro event regex patterns
PRIORITY_PRICE_PATTERNS = [
    r"\bbitcoin\b.*\$", r"\bbtc\b.*\$", r"\bhit \$", r"\babove\b", r"\breach\b",
    r"\bfed rate\b", r"\brate cut\b", r"\binterest rate\b", r"\bhold \$",
    r"\bbitcoin\b", r"\bbtc\b", r"\bethereum\b", r"\beth\b", r"\bsolana\b", r"\bsol\b"
]


class PolymarketLiveCollector:
    """
    Asynchronous collector streaming real-time Polymarket prediction market CLOB data.
    - Discovers active high-volume Crypto & Macro Price Strike markets via Gamma API.
    - Subscribes to real-time order books and price updates.
    - Persists market data to Parquet on D: drive.
    - Maintains in-memory live quotes for real-time dashboard radar.
    """
    def __init__(
        self,
        config: CollectorConfig = GLOBAL_CONFIG,
        max_markets: int = 10
    ):
        self.config = config
        self.max_markets = max_markets
        self.is_running = False
        self.active_token_ids: List[str] = []
        self.market_metadata: Dict[str, Dict[str, Any]] = {}
        self.live_quotes: Dict[str, Dict[str, Any]] = {}
        self.orderbook_writer = AsyncParquetWriter("orderbooks", "polymarket", config)
        self.trade_writer = AsyncParquetWriter("trades", "polymarket", config)

    async def fetch_top_active_markets(self) -> List[Dict[str, Any]]:
        """Queries Gamma API and prioritizes direct Bitcoin price strikes, Fed rates, and macro markets."""
        url = "https://gamma-api.polymarket.com/events?limit=300&active=true&closed=false"
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, timeout=10) as resp:
                    if resp.status == 200:
                        events = await resp.json()
                        matched_events = []
                        
                        for event in events:
                            title = event.get("title", "")
                            markets = event.get("markets", [])
                            q_text = " ".join([m.get("question", "") for m in markets])
                            combined = f"{title} {q_text}"
                            
                            # Prioritize price strikes (e.g. Bitcoin $150k, Fed Rate cuts, El Salvador $1B BTC)
                            score = 0
                            if any(re.search(pat, combined, re.I) for pat in PRIORITY_PRICE_PATTERNS[:5]):
                                score += 5  # High priority direct price / rate event
                            elif any(re.search(pat, combined, re.I) for pat in PRIORITY_PRICE_PATTERNS[5:]):
                                score += 2  # General crypto event
                                
                            if score > 0:
                                matched_events.append((score, title, markets))
                        
                        # Sort by price relevance score
                        matched_events.sort(key=lambda x: x[0], reverse=True)
                        
                        tokens = []
                        for _, title, markets in matched_events:
                            for m in markets:
                                clob_id = m.get("clobTokenIds")
                                if clob_id:
                                    try:
                                        token_list = json.loads(clob_id) if isinstance(clob_id, str) else clob_id
                                        for t_id in token_list:
                                            tokens.append(t_id)
                                            self.market_metadata[t_id] = {
                                                "title": title,
                                                "question": m.get("question", ""),
                                                "token_id": t_id,
                                                "outcomes": m.get("outcomes", ""),
                                                "volume_24h": float(m.get("volume24hr", 0.0) or 0.0)
                                            }
                                    except Exception:
                                        pass
                        
                        self.active_token_ids = tokens[:self.max_markets]
                        logger.info(f"Discovered {len(self.active_token_ids)} active Price-Strike Polymarket asset tokens.")
                        
                        for t_id in self.active_token_ids:
                            meta = self.market_metadata.get(t_id, {})
                            self.live_quotes[t_id] = {
                                "token_id": t_id,
                                "title": meta.get("title", "Bitcoin Price Strike Market"),
                                "question": meta.get("question", "Price Target Outcome"),
                                "best_bid": 0.50,
                                "best_ask": 0.52,
                                "mid_price": 0.51,
                                "spread": 0.02,
                                "implied_prob_pct": 51.0,
                                "volume_24h": meta.get("volume_24h", 0.0),
                                "updated_at": int(time.time() * 1000)
                            }
                        return list(self.market_metadata.values())
        except Exception as e:
            logger.warning(f"Could not fetch Polymarket active markets: {e}")
        return []

    async def start(self):
        """Starts WebSocket subscription to active Polymarket tokens."""
        if not self.active_token_ids:
            await self.fetch_top_active_markets()

        if not self.active_token_ids:
            logger.warning("No Polymarket tokens found to stream.")
            return

        self.is_running = True
        backoff = 1.0

        while self.is_running:
            try:
                logger.info(f"Connecting to Polymarket CLOB WS: {self.config.poly_clob_ws}")
                async with websockets.connect(
                    self.config.poly_clob_ws,
                    ping_interval=20,
                    ping_timeout=10
                ) as ws:
                    sub_msg = {
                        "assets_ids": self.active_token_ids,
                        "type": "market"
                    }
                    await ws.send(json.dumps(sub_msg))
                    logger.info(f"Subscribed to {len(self.active_token_ids)} Polymarket assets.")
                    backoff = 1.0

                    while self.is_running:
                        msg = await ws.recv()
                        await self._handle_message(msg)

            except (websockets.ConnectionClosed, Exception) as e:
                if not self.is_running:
                    break
                logger.warning(f"Polymarket WS disconnected: {e}. Reconnecting in {backoff:.1f}s...")
                await asyncio.sleep(backoff)
                backoff = min(30.0, backoff * 1.5)

    async def stop(self):
        """Stops collector and flushes storage."""
        self.is_running = False
        await self.orderbook_writer.flush()
        await self.trade_writer.flush()
        logger.info("Polymarket collector stopped and flushed.")

    async def _handle_message(self, raw_msg: str):
        try:
            data = json.loads(raw_msg)
            if isinstance(data, list):
                for item in data:
                    await self._process_item(item)
            elif isinstance(data, dict):
                await self._process_item(data)
        except Exception as e:
            logger.debug(f"Polymarket parse error: {e}")

    async def _process_item(self, item: Dict[str, Any]):
        asset_id = item.get("asset_id")
        event_type = item.get("event_type")
        ts = int(time.time() * 1000)

        if event_type == "book" or "bids" in item or "asks" in item:
            bids = item.get("bids", [])
            asks = item.get("asks", [])
            best_bid = float(bids[0].get("price", 0.0)) if bids else 0.0
            best_ask = float(asks[0].get("price", 0.0)) if asks else 0.0
            
            mid = 0.5 * (best_bid + best_ask) if (best_bid and best_ask) else (best_bid or best_ask)
            spread = best_ask - best_bid if (best_bid and best_ask) else 0.0
            
            record = {
                "timestamp": ts,
                "token_id": str(asset_id),
                "best_bid": best_bid,
                "best_ask": best_ask,
                "mid_price": mid,
                "spread": spread
            }
            
            meta = self.market_metadata.get(str(asset_id), {})
            self.live_quotes[str(asset_id)] = {
                "token_id": str(asset_id),
                "title": meta.get("title", "Bitcoin Price Strike Market"),
                "question": meta.get("question", "Price Target Outcome"),
                "best_bid": round(best_bid, 3),
                "best_ask": round(best_ask, 3),
                "mid_price": round(mid, 3),
                "spread": round(spread, 3),
                "implied_prob_pct": round(mid * 100, 1),
                "volume_24h": meta.get("volume_24h", 0.0),
                "updated_at": ts
            }
            
            await self.orderbook_writer.add_record(record)