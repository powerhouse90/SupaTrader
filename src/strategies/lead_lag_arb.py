"""
Strategy 3: Cross-Market Lead-Lag Arbitrageur (Hyperliquid Perp -> Polymarket CLOB)
"""

from typing import Dict, Any, Optional
from src.execution.polymarket_oms import PolymarketOMS


class CrossMarketLeadLagStrategy:
    """
    Monitors sub-second fast price moves on Hyperliquid Perps to identify
    stale limit orders on Polymarket prediction contracts.
    """
    def __init__(
        self,
        perp_symbol: str,
        poly_token_id: str,
        poly_oms: PolymarketOMS,
        move_threshold_pct: float = 0.015, # 1.5% fast move
        bet_size_usd: float = 500.0
    ):
        self.perp_symbol = perp_symbol
        self.poly_token_id = poly_token_id
        self.poly_oms = poly_oms
        self.move_threshold_pct = move_threshold_pct
        self.bet_size_usd = bet_size_usd
        self.reference_price: Optional[float] = None

    def on_perp_price(self, perp_price: float) -> Optional[Dict[str, Any]]:
        if self.reference_price is None:
            self.reference_price = perp_price
            return None

        pct_change = (perp_price - self.reference_price) / self.reference_price
        
        if pct_change >= self.move_threshold_pct:
            # Bullish fast jump -> Buy YES on Polymarket
            res = self.poly_oms.submit_bet(
                token_id=self.poly_token_id,
                side="BUY",
                price=0.60,
                dollar_size=self.bet_size_usd
            )
            self.reference_price = perp_price
            return {"action": "LEAD_LAG_BUY", "perp_pct": pct_change, "result": res}
            
        elif pct_change <= -self.move_threshold_pct:
            # Bearish fast drop -> Sell / Buy NO
            res = self.poly_oms.submit_bet(
                token_id=self.poly_token_id,
                side="SELL",
                price=0.40,
                dollar_size=self.bet_size_usd
            )
            self.reference_price = perp_price
            return {"action": "LEAD_LAG_SELL", "perp_pct": pct_change, "result": res}
            
        return None