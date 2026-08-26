"""
Risk Guardian & Hard Circuit Breaker Architecture (AFML Chapter 14, 15)
"""

import time
import logging
from dataclasses import dataclass
from typing import Dict, Any, Optional

logger = logging.getLogger("RiskGuardian")


@dataclass
class RiskLimits:
    max_daily_drawdown_pct: float = 0.05   # 5% Max Daily Drawdown ($2.50 on $50 bankroll)
    max_single_position_pct: float = 0.40  # 40% Max Single Position ($20.00 on $50 bankroll)
    max_total_leverage: float = 2.0        # 2.0x Max Gross Leverage ($100.00 total exposure)
    min_order_notional_usd: float = 10.0   # $10 Hyperliquid exchange minimum
    max_var_99_pct: float = 0.04           # 4% Cornish-Fisher 99% VaR limit


class RiskGuardian:
    """
    Non-negotiable Risk Engine enforcing drawdown stops and leverage limits.
    """
    def __init__(self, initial_capital: float = 50.0, limits: Optional[RiskLimits] = None):
        self.initial_capital = initial_capital
        self.current_equity = initial_capital
        self.peak_equity = initial_capital
        self.day_start_equity = initial_capital
        self.limits = limits or RiskLimits()
        
        self.is_halted = False
        self.halt_reason = ""
        self.last_reset_day = time.strftime("%Y-%m-%d")

    def update_equity(self, current_equity: float):
        """Updates equity, tracks high-water mark, and triggers circuit breakers."""
        self._check_daily_reset()
        self.current_equity = current_equity
        if current_equity > self.peak_equity:
            self.peak_equity = current_equity
            
        # 1. Daily Drawdown Circuit Breaker
        daily_dd = (self.day_start_equity - self.current_equity) / self.day_start_equity
        if daily_dd >= self.limits.max_daily_drawdown_pct:
            self.trigger_halt(f"Daily Drawdown {daily_dd*100:.2f}% exceeded limit {self.limits.max_daily_drawdown_pct*100:.2f}%")

    def validate_order(
        self,
        symbol: str,
        requested_notional: float,
        current_positions_notional: float
    ) -> Dict[str, Any]:
        """Validates whether a new order passes all risk filters."""
        if self.is_halted:
            return {"allowed": False, "reason": f"Trading halted: {self.halt_reason}"}
            
        # 1. Check minimum notional size
        if requested_notional < self.limits.min_order_notional_usd:
            return {"allowed": False, "reason": f"Order size ${requested_notional:.2f} below exchange minimum ${self.limits.min_order_notional_usd:.2f}"}

        # 2. Single Position Limit ($20 max on $50 account)
        max_pos_allowed = self.current_equity * self.limits.max_single_position_pct
        if requested_notional > max_pos_allowed:
            return {"allowed": False, "reason": f"Order ${requested_notional:.2f} exceeds single position cap ${max_pos_allowed:.2f}"}
            
        # 3. Total Leverage Limit (2x max)
        total_future_notional = current_positions_notional + requested_notional
        max_leverage_notional = self.current_equity * self.limits.max_total_leverage
        if total_future_notional > max_leverage_notional:
            return {"allowed": False, "reason": f"Total exposure ${total_future_notional:.2f} exceeds 2x leverage cap ${max_leverage_notional:.2f}"}
            
        return {"allowed": True, "reason": "Order approved by Risk Guardian"}

    def trigger_halt(self, reason: str):
        self.is_halted = True
        self.halt_reason = reason
        logger.critical(f"🚨 EMERGENCY CIRCUIT BREAKER TRIGGERED: {reason}")

    def reset_halt(self):
        self.is_halted = False
        self.halt_reason = ""
        logger.info("🟢 Circuit breaker manually reset.")

    def _check_daily_reset(self):
        today = time.strftime("%Y-%m-%d")
        if today != self.last_reset_day:
            self.day_start_equity = self.current_equity
            self.last_reset_day = today
            if self.is_halted and "Daily Drawdown" in self.halt_reason:
                self.reset_halt()