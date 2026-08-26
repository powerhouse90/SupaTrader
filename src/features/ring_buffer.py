"""
Real-Time In-Memory Streaming Feature Ring Buffer
"""

from collections import deque
from typing import Dict, Any, Optional, List
import numpy as np
import pandas as pd
from src.features.bars import Bar
from src.features.kalman_filter import KalmanHedgeRatio
from src.features.order_flow import StreamingLevel1OFI


class StreamingFeatureBuffer:
    """
    Maintains a low-latency ring buffer of recent market states and calculates
    real-time features (OFI, Kalman Z-Scores, Volatility, Micro-Price drift) on the fly.
    """
    def __init__(
        self,
        symbol: str,
        max_bars: int = 500,
        max_ticks: int = 2000
    ):
        self.symbol = symbol
        self.max_bars = max_bars
        self.max_ticks = max_ticks
        
        self.bars: deque = deque(maxlen=max_bars)
        self.ticks: deque = deque(maxlen=max_ticks)
        
        self.ofi_calculator = StreamingLevel1OFI()
        self.latest_mid_price: float = 0.0
        self.latest_spread: float = 0.0
        self.latest_ofi: float = 0.0

    def add_tick(self, timestamp: int, price: float, volume: float, side: int):
        """Appends tick to buffer."""
        self.ticks.append({
            "timestamp": timestamp,
            "price": price,
            "volume": volume,
            "side": side
        })

    def update_l2(self, best_bid_px: float, best_bid_sz: float, best_ask_px: float, best_ask_sz: float):
        """Updates L2 state and computes streaming OFI."""
        self.latest_mid_price = 0.5 * (best_bid_px + best_ask_px)
        self.latest_spread = best_ask_px - best_bid_px
        self.latest_ofi = self.ofi_calculator.update(
            best_bid_price=best_bid_px,
            best_bid_size=best_bid_sz,
            best_ask_price=best_ask_px,
            best_ask_size=best_ask_sz
        )

    def add_bar(self, bar: Bar):
        """Appends completed bar to buffer."""
        self.bars.append(bar.to_dict())

    def get_feature_snapshot(self) -> Dict[str, float]:
        """
        Extracts current feature state vector for predictive models.
        """
        if len(self.bars) < 5:
            # Not enough history yet
            return {
                "mid_price": self.latest_mid_price,
                "spread": self.latest_spread,
                "ofi": self.latest_ofi,
                "rolling_vol_5": 0.0,
                "bar_count": len(self.bars)
            }
            
        closes = np.array([b["close"] for b in self.bars])
        returns = np.diff(closes) / closes[:-1]
        
        rolling_vol = float(np.std(returns[-20:]) if len(returns) >= 20 else np.std(returns))
        last_bar = self.bars[-1]
        buy_sell_ratio = last_bar["buy_volume"] / max(1e-4, last_bar["sell_volume"])
        
        return {
            "mid_price": self.latest_mid_price,
            "spread": self.latest_spread,
            "ofi": self.latest_ofi,
            "rolling_vol": rolling_vol,
            "buy_sell_ratio": float(buy_sell_ratio),
            "last_close": float(closes[-1]),
            "bar_count": len(self.bars)
        }