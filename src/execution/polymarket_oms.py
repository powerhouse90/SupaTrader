"""
Polymarket CLOB Order Management System (OMS)
"""

import time
from typing import Dict, Any, Optional
from dataclasses import dataclass, field


@dataclass
class PolyOrder:
    order_id: str
    token_id: str
    side: str  # 'BUY' or 'SELL'
    price: float  # [0.00, 1.00]
    size: float
    status: str = "FILLED"
    timestamp: int = field(default_factory=lambda: int(time.time() * 1000))


class PolymarketOMS:
    """
    Manages order creation and execution for Polymarket binary prediction contracts.
    """
    def __init__(self, paper_trading: bool = True):
        self.paper_trading = paper_trading
        self.orders: Dict[str, PolyOrder] = {}
        self.positions: Dict[str, float] = {}
        self.counter = 0

    def submit_bet(
        self,
        token_id: str,
        side: str,
        price: float,
        dollar_size: float
    ) -> Dict[str, Any]:
        """Submits a discrete outcome bet."""
        self.counter += 1
        oid = f"POLY_{int(time.time())}_{self.counter}"
        token_size = dollar_size / max(1e-4, price)
        
        order = PolyOrder(
            order_id=oid,
            token_id=token_id,
            side=side,
            price=price,
            size=token_size
        )
        self.orders[oid] = order
        curr = self.positions.get(token_id, 0.0)
        self.positions[token_id] = curr + (token_size if side == "BUY" else -token_size)
        
        return {"success": True, "order": order}