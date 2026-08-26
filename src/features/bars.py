"""
Financial Data Structures (Advances in Financial Machine Learning, Chapter 2)

Implements:
- Tick rule sign extraction: b_t in {-1, 1}
- Standard Bars: Tick Bars, Volume Bars, Dollar Bars
- Information-Driven Bars: Tick Imbalance Bars (TIBs), Volume Imbalance Bars (VIBs),
  Dollar Imbalance Bars (DIBs), Dollar Runs Bars (DRBs)
"""

from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Iterator
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Bar:
    """Standard OHLCV + Microstructure Bar Representation."""
    timestamp_open: int
    timestamp_close: int
    symbol: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    dollar_volume: float
    vwap: float
    tick_count: int
    buy_volume: float
    sell_volume: float
    bar_type: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp_open": self.timestamp_open,
            "timestamp_close": self.timestamp_close,
            "symbol": self.symbol,
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
            "volume": self.volume,
            "dollar_volume": self.dollar_volume,
            "vwap": self.vwap,
            "tick_count": self.tick_count,
            "buy_volume": self.buy_volume,
            "sell_volume": self.sell_volume,
            "bar_type": self.bar_type,
        }


def apply_tick_rule(prices: np.ndarray) -> np.ndarray:
    """
    Computes tick rule signs b_t in {-1, 1}:
    b_t = b_{t-1} if delta p_t == 0 else sign(delta p_t)
    with b_0 = 1 if undefined.
    """
    n = len(prices)
    if n == 0:
        return np.array([], dtype=np.int8)

    diffs = np.diff(prices)
    signs = np.sign(diffs).astype(np.int8)
    
    b = np.zeros(n, dtype=np.int8)
    b[0] = 1

    for i in range(1, n):
        if signs[i - 1] != 0:
            b[i] = signs[i - 1]
        else:
            b[i] = b[i - 1]
    return b


class StandardBarBuilder:
    def __init__(self, symbol: str, threshold: float, metric: str = "dollar"):
        assert metric in ("tick", "volume", "dollar"), f"Invalid metric: {metric}"
        assert threshold > 0, "Threshold must be positive"
        self.symbol = symbol
        self.threshold = threshold
        self.metric = metric
        self._reset()

    def _reset(self):
        self.accum_metric = 0.0
        self.open_p: Optional[float] = None
        self.high_p = -np.inf
        self.low_p = np.inf
        self.close_p = 0.0
        self.total_vol = 0.0
        self.total_dollar_vol = 0.0
        self.tick_cnt = 0
        self.buy_vol = 0.0
        self.sell_vol = 0.0
        self.ts_open = 0
        self.ts_close = 0
        self.last_price: Optional[float] = None
        self.last_sign: int = 1

    def process_tick(
        self,
        timestamp: int,
        price: float,
        volume: float,
        side: Optional[int] = None
    ) -> Optional[Bar]:
        if self.open_p is None:
            self.open_p = price
            self.ts_open = timestamp

        if side is not None and side in (-1, 1):
            sign = side
        else:
            if self.last_price is not None:
                delta = price - self.last_price
                sign = 1 if delta > 0 else (-1 if delta < 0 else self.last_sign)
            else:
                sign = 1
        self.last_price = price
        self.last_sign = sign

        self.high_p = max(self.high_p, price)
        self.low_p = min(self.low_p, price)
        self.close_p = price
        self.total_vol += volume
        dollar_val = price * volume
        self.total_dollar_vol += dollar_val
        self.tick_cnt += 1
        self.ts_close = timestamp

        if sign == 1:
            self.buy_vol += volume
        else:
            self.sell_vol += volume

        if self.metric == "tick":
            self.accum_metric += 1
        elif self.metric == "volume":
            self.accum_metric += volume
        elif self.metric == "dollar":
            self.accum_metric += dollar_val

        if self.accum_metric >= self.threshold:
            vwap = self.total_dollar_vol / self.total_vol if self.total_vol > 0 else self.close_p
            bar = Bar(
                timestamp_open=self.ts_open,
                timestamp_close=self.ts_close,
                symbol=self.symbol,
                open=self.open_p,
                high=self.high_p,
                low=self.low_p,
                close=self.close_p,
                volume=self.total_vol,
                dollar_volume=self.total_dollar_vol,
                vwap=vwap,
                tick_count=self.tick_cnt,
                buy_volume=self.buy_vol,
                sell_volume=self.sell_vol,
                bar_type=f"standard_{self.metric}",
            )
            self._reset()
            return bar
        return None

    def batch_process(self, df_ticks: pd.DataFrame) -> pd.DataFrame:
        bars = []
        for row in df_ticks.itertuples():
            ts = int(row.timestamp)
            p = float(row.price)
            v = float(row.volume)
            s = int(row.side) if hasattr(row, "side") else None
            bar = self.process_tick(ts, p, v, s)
            if bar:
                bars.append(bar.to_dict())
        return pd.DataFrame(bars)


class ImbalanceBarBuilder:
    def __init__(
        self,
        symbol: str,
        expected_t_init: float,
        metric: str = "dollar",
        alpha: float = 0.05
    ):
        assert metric in ("tick", "volume", "dollar")
        self.symbol = symbol
        self.metric = metric
        self.exp_t = float(expected_t_init)
        self.alpha = float(alpha)
        self.exp_imbalance = 0.5 if metric == "tick" else (10.0 if metric == "volume" else 1000.0)
        self._reset()

    def _reset(self):
        self.theta = 0.0
        self.open_p: Optional[float] = None
        self.high_p = -np.inf
        self.low_p = np.inf
        self.close_p = 0.0
        self.total_vol = 0.0
        self.total_dollar_vol = 0.0
        self.tick_cnt = 0
        self.buy_vol = 0.0
        self.sell_vol = 0.0
        self.ts_open = 0
        self.ts_close = 0
        self.last_price: Optional[float] = None
        self.last_sign: int = 1
        self.signed_metric_history: List[float] = []

    def process_tick(
        self,
        timestamp: int,
        price: float,
        volume: float,
        side: Optional[int] = None
    ) -> Optional[Bar]:
        if self.open_p is None:
            self.open_p = price
            self.ts_open = timestamp

        if side is not None and side in (-1, 1):
            sign = side
        else:
            if self.last_price is not None:
                delta = price - self.last_price
                sign = 1 if delta > 0 else (-1 if delta < 0 else self.last_sign)
            else:
                sign = 1
        self.last_price = price
        self.last_sign = sign

        self.high_p = max(self.high_p, price)
        self.low_p = min(self.low_p, price)
        self.close_p = price
        self.total_vol += volume
        dollar_val = price * volume
        self.total_dollar_vol += dollar_val
        self.tick_cnt += 1
        self.ts_close = timestamp

        if sign == 1:
            self.buy_vol += volume
        else:
            self.sell_vol += volume

        v_t = 1.0 if self.metric == "tick" else (volume if self.metric == "volume" else dollar_val)
        signed_v = sign * v_t
        self.theta += signed_v
        self.signed_metric_history.append(signed_v)

        threshold = self.exp_t * max(abs(self.exp_imbalance), 1e-4)

        if abs(self.theta) >= threshold:
            vwap = self.total_dollar_vol / self.total_vol if self.total_vol > 0 else self.close_p
            bar = Bar(
                timestamp_open=self.ts_open,
                timestamp_close=self.ts_close,
                symbol=self.symbol,
                open=self.open_p,
                high=self.high_p,
                low=self.low_p,
                close=self.close_p,
                volume=self.total_vol,
                dollar_volume=self.total_dollar_vol,
                vwap=vwap,
                tick_count=self.tick_cnt,
                buy_volume=self.buy_vol,
                sell_volume=self.sell_vol,
                bar_type=f"imbalance_{self.metric}",
            )
            self.exp_t = (1 - self.alpha) * self.exp_t + self.alpha * self.tick_cnt
            bar_mean_imbal = np.mean(self.signed_metric_history)
            self.exp_imbalance = (1 - self.alpha) * self.exp_imbalance + self.alpha * bar_mean_imbal
            self._reset()
            return bar
        return None


class RunsBarBuilder:
    def __init__(
        self,
        symbol: str,
        expected_t_init: float,
        metric: str = "dollar",
        alpha: float = 0.05
    ):
        assert metric in ("tick", "volume", "dollar")
        self.symbol = symbol
        self.metric = metric
        self.exp_t = float(expected_t_init)
        self.alpha = float(alpha)
        self.exp_buy_prob = 0.5
        self.exp_buy_metric = 1.0 if metric == "tick" else (10.0 if metric == "volume" else 1000.0)
        self.exp_sell_metric = 1.0 if metric == "tick" else (10.0 if metric == "volume" else 1000.0)
        self._reset()

    def _reset(self):
        self.buy_theta = 0.0
        self.sell_theta = 0.0
        self.open_p: Optional[float] = None
        self.high_p = -np.inf
        self.low_p = np.inf
        self.close_p = 0.0
        self.total_vol = 0.0
        self.total_dollar_vol = 0.0
        self.tick_cnt = 0
        self.buy_vol = 0.0
        self.sell_vol = 0.0
        self.ts_open = 0
        self.ts_close = 0
        self.last_price: Optional[float] = None
        self.last_sign: int = 1
        self.signs_history: List[int] = []

    def process_tick(
        self,
        timestamp: int,
        price: float,
        volume: float,
        side: Optional[int] = None
    ) -> Optional[Bar]:
        if self.open_p is None:
            self.open_p = price
            self.ts_open = timestamp

        if side is not None and side in (-1, 1):
            sign = side
        else:
            if self.last_price is not None:
                delta = price - self.last_price
                sign = 1 if delta > 0 else (-1 if delta < 0 else self.last_sign)
            else:
                sign = 1
        self.last_price = price
        self.last_sign = sign

        self.high_p = max(self.high_p, price)
        self.low_p = min(self.low_p, price)
        self.close_p = price
        self.total_vol += volume
        dollar_val = price * volume
        self.total_dollar_vol += dollar_val
        self.tick_cnt += 1
        self.ts_close = timestamp

        if sign == 1:
            self.buy_vol += volume
        else:
            self.sell_vol += volume

        v_t = 1.0 if self.metric == "tick" else (volume if self.metric == "volume" else dollar_val)
        if sign == 1:
            self.buy_theta += v_t
        else:
            self.sell_theta += v_t
        self.signs_history.append(sign)

        run_val = max(self.buy_theta, self.sell_theta)
        expected_run = self.exp_t * max(
            self.exp_buy_prob * self.exp_buy_metric,
            (1.0 - self.exp_buy_prob) * self.exp_sell_metric
        )
        threshold = max(expected_run, 1e-4)

        if run_val >= threshold:
            vwap = self.total_dollar_vol / self.total_vol if self.total_vol > 0 else self.close_p
            bar = Bar(
                timestamp_open=self.ts_open,
                timestamp_close=self.ts_close,
                symbol=self.symbol,
                open=self.open_p,
                high=self.high_p,
                low=self.low_p,
                close=self.close_p,
                volume=self.total_vol,
                dollar_volume=self.total_dollar_vol,
                vwap=vwap,
                tick_count=self.tick_cnt,
                buy_volume=self.buy_vol,
                sell_volume=self.sell_vol,
                bar_type=f"runs_{self.metric}",
            )
            self.exp_t = (1.0 - self.alpha) * self.exp_t + self.alpha * self.tick_cnt
            buy_ratio = sum(1 for s in self.signs_history if s == 1) / max(1, len(self.signs_history))
            self.exp_buy_prob = (1.0 - self.alpha) * self.exp_buy_prob + self.alpha * buy_ratio
            self._reset()
            return bar
        return None