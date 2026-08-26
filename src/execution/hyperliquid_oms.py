"""
Hyperliquid Order Management System (OMS) with Execution Simulation & Real-Time PnL Tracking
"""

import time
import logging
from dataclasses import dataclass
from typing import Dict, Any, Optional, List
from src.risk.circuit_breaker import RiskGuardian
from src.execution.impact_model import square_root_price_impact

logger = logging.getLogger("HyperliquidOMS")


@dataclass
class Order:
    order_id: str
    symbol: str
    side: int  # 1 = Buy/Long, -1 = Sell/Short
    price: float
    size: float
    order_type: str = "market"  # "market" or "limit"
    status: str = "OPEN"  # "OPEN", "FILLED", "CANCELLED", "REJECTED"
    filled_price: float = 0.0
    fee_paid: float = 0.0
    timestamp: float = 0.0


class HyperliquidOMS:
    """
    Manages order lifecycle, positions, fee accounting, and real-time PnL tracking.
    """
    def __init__(
        self,
        risk_guardian: RiskGuardian,
        paper_trading: bool = True,
        maker_rebate: float = -0.00002,  # -0.002% Maker Rebate
        taker_fee: float = 0.00035       # +0.035% Taker Fee
    ):
        self.risk_guardian = risk_guardian
        self.paper_trading = paper_trading
        self.maker_rebate = maker_rebate
        self.taker_fee = taker_fee
        
        self.cash_balance = risk_guardian.initial_capital
        self.positions: Dict[str, float] = {}       # symbol -> signed contract size
        self.entry_prices: Dict[str, float] = {}   # symbol -> weighted average entry price
        self.orders: Dict[str, Order] = {}
        self.total_fees_paid = 0.0
        self.realized_pnl = 0.0
        self.order_counter = 0

    def submit_order(
        self,
        symbol: str,
        side: int,
        size: float,
        price: float,
        order_type: str = "market",
        daily_volume_v: float = 1e8,
        daily_volatility_sigma: float = 0.04
    ) -> Dict[str, Any]:
        """Submits an order through risk checks and routes to execution."""
        self.order_counter += 1
        oid = f"HL_{int(time.time())}_{self.order_counter}"
        notional = price * size
        current_pos_notional = sum(abs(sz * price) for sz in self.positions.values())
        
        # 1. Risk Check
        risk_check = self.risk_guardian.validate_order(symbol, notional, current_pos_notional)
        if not risk_check["allowed"]:
            return {"success": False, "reason": risk_check["reason"], "order_id": oid}

        # 2. Paper Execution
        if self.paper_trading:
            order = Order(
                order_id=oid,
                symbol=symbol,
                side=side,
                price=price,
                size=size,
                order_type=order_type,
                timestamp=time.time()
            )
            
            if order_type == "market":
                # Apply Square-Root Law slippage
                slippage_bps = square_root_price_impact(
                    order_size_q=size,
                    adv_volume_v=daily_volume_v,
                    daily_volatility=daily_volatility_sigma
                )
                fill_price = price * (1.0 + slippage_bps) if side > 0 else price * (1.0 - slippage_bps)
                fee_rate = self.taker_fee
            else:
                fill_price = price
                fee_rate = self.maker_rebate

            fee_paid = max(0.0005, notional * fee_rate)
            self.cash_balance -= fee_paid
            self.total_fees_paid += fee_paid
            
            order.status = "FILLED"
            order.filled_price = fill_price
            order.fee_paid = fee_paid
            self.orders[oid] = order
            
            # Update Position & Entry Price Accounting
            prev_pos = self.positions.get(symbol, 0.0)
            prev_entry = self.entry_prices.get(symbol, fill_price)
            if prev_entry <= 0.0:
                prev_entry = fill_price
                
            new_pos = prev_pos + (side * size)
            
            # Realized PnL on position reduction or closing
            if abs(prev_pos) > 1e-7 and ((prev_pos > 0 and side < 0) or (prev_pos < 0 and side > 0)):
                closed_sz = min(abs(prev_pos), size)
                if prev_pos > 0:
                    pnl = closed_sz * (fill_price - prev_entry)
                else:
                    pnl = closed_sz * (prev_entry - fill_price)
                self.realized_pnl += pnl
                self.cash_balance += pnl
            
            # Position Entry Price Update
            if abs(new_pos) < 1e-7:
                # Fully closed
                self.positions[symbol] = 0.0
                self.entry_prices.pop(symbol, None)
            elif (prev_pos >= 0 and side > 0) or (prev_pos <= 0 and side < 0):
                # Increasing position: weighted average entry price
                total_sz = abs(prev_pos) + size
                self.entry_prices[symbol] = (abs(prev_pos) * prev_entry + size * fill_price) / total_sz
                self.positions[symbol] = new_pos
            else:
                # Partially closed or flipped
                if (prev_pos > 0 and new_pos < 0) or (prev_pos < 0 and new_pos > 0):
                    # Flipped direction: entry price is the new fill price
                    self.entry_prices[symbol] = fill_price
                else:
                    # Partial close: entry price remains the same
                    self.entry_prices[symbol] = prev_entry
                self.positions[symbol] = new_pos
                
            return {"success": True, "order_id": oid, "filled_price": fill_price, "fee": fee_paid}
            
        return {"success": False, "reason": "Live execution not enabled"}

    def get_positions_detail(self, mark_prices: Dict[str, float]) -> List[Dict[str, Any]]:
        """Computes detailed position states with live unrealized PnL."""
        details = []
        for sym, sz in self.positions.items():
            if abs(sz) < 1e-7:
                continue
            mark = mark_prices.get(sym, self.entry_prices.get(sym, 0.0))
            entry = self.entry_prices.get(sym, mark)
            if entry <= 0.0:
                entry = mark
            
            side_str = "LONG" if sz > 0 else "SHORT"
            notional = abs(sz) * mark
            
            if sz > 0:
                unrealized_pnl = sz * (mark - entry)
            else:
                unrealized_pnl = abs(sz) * (entry - mark)
                
            pnl_pct = (unrealized_pnl / max(1e-4, abs(sz) * entry)) * 100 if entry > 0 else 0.0
            
            details.append({
                "symbol": sym,
                "side": side_str,
                "size": abs(sz),
                "entry_price": entry,
                "mark_price": mark,
                "notional_usd": notional,
                "unrealized_pnl": unrealized_pnl,
                "unrealized_pnl_pct": pnl_pct
            })
        return details