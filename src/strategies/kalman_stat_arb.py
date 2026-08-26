"""
Online Kalman Filter Dynamic Pairs Stat-Arb Strategy (Quantitative Trading, Ch 3 & 7)
"""

import time
import logging
import numpy as np
from typing import Dict, Any, Optional
from src.features.kalman_filter import OnlineKalmanFilter
from src.execution.hyperliquid_oms import HyperliquidOMS

logger = logging.getLogger("KalmanStatArb")


class KalmanStatArbStrategy:
    """
    Continuous cointegration pair trader updating dynamic hedge ratio beta_t on each price update.
    """
    def __init__(
        self,
        symbol_y: str,
        symbol_x: str,
        oms: HyperliquidOMS,
        entry_z_score: float = 2.0,
        exit_z_score: float = 0.5,
        base_bet_usd: float = 1000.0,
        delta: float = 1e-4,
        vt: float = 1e-3
    ):
        self.symbol_y = symbol_y
        self.symbol_x = symbol_x
        self.oms = oms
        self.entry_z = entry_z_score
        self.exit_z = exit_z_score
        self.base_bet_usd = base_bet_usd
        
        self.kalman = OnlineKalmanFilter(delta=delta, vt=vt)
        self.current_position = 0  # 1 = Long Spread (Long Y, Short X), -1 = Short Spread, 0 = Flat
        self.last_spread = 0.0

    def on_prices(self, price_y: float, price_x: float) -> Optional[Dict[str, Any]]:
        """Evaluates pair prices, updates Kalman state, and routes orders on z-score crossings."""
        alpha, beta, spread_error, q_t = self.kalman.update(price_y, price_x)
        self.last_spread = spread_error
        
        # Standardized z-score
        z_score = float(spread_error / np.sqrt(max(1e-6, q_t)))
        
        # Entry Logic
        if self.current_position == 0:
            if z_score >= self.entry_z:
                # Spread is too wide -> Short Y, Long X
                self._execute_spread_trade(side_y=-1, side_x=1, beta=beta, price_y=price_y, price_x=price_x)
                self.current_position = -1
                return {"action": "ENTER_SHORT_SPREAD", "z_score": z_score, "hedge_ratio_beta": beta}
            elif z_score <= -self.entry_z:
                # Spread is too narrow -> Long Y, Short X
                self._execute_spread_trade(side_y=1, side_x=-1, beta=beta, price_y=price_y, price_x=price_x)
                self.current_position = 1
                return {"action": "ENTER_LONG_SPREAD", "z_score": z_score, "hedge_ratio_beta": beta}
                
        # Exit / Mean-Reversion Logic
        elif self.current_position != 0:
            if abs(z_score) <= self.exit_z:
                # Close pair spread
                self._close_spread(price_y=price_y, price_x=price_x)
                self.current_position = 0
                return {"action": "EXIT_SPREAD", "z_score": z_score, "hedge_ratio_beta": beta}
                
        return None

    def _execute_spread_trade(self, side_y: int, side_x: int, beta: float, price_y: float, price_x: float):
        notional_y = self.base_bet_usd
        notional_x = self.base_bet_usd * abs(beta)
        
        sz_y = notional_y / price_y
        sz_x = notional_x / price_x
        
        self.oms.submit_order(self.symbol_y, side=side_y, size=sz_y, price=price_y, order_type="market")
        self.oms.submit_order(self.symbol_x, side=side_x, size=sz_x, price=price_x, order_type="market")

    def _close_spread(self, price_y: float, price_x: float):
        pos_y = self.oms.positions.get(self.symbol_y, 0.0)
        pos_x = self.oms.positions.get(self.symbol_x, 0.0)
        
        if pos_y != 0:
            self.oms.submit_order(self.symbol_y, side=-1 if pos_y > 0 else 1, size=abs(pos_y), price=price_y, order_type="market")
        if pos_x != 0:
            self.oms.submit_order(self.symbol_x, side=-1 if pos_x > 0 else 1, size=abs(pos_x), price=price_x, order_type="market")