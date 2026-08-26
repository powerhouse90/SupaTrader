"""
Strategy 1: Hawkes Liquidation Cascade Momentum Rider (Bouchaud Ch 9, AFML Ch 3 & 10)
"""

from typing import Dict, Any, Optional
from src.features.hawkes import StreamingHawkesProcess
from src.features.order_flow import StreamingLevel1OFI
from src.execution.hyperliquid_oms import HyperliquidOMS


class CascadeMomentumStrategy:
    """
    Rides liquidation cascades and aggressive order flow surges.
    Trigger: Hawkes Branching Ratio eta >= 1.0 (Self-exciting cluster) + OFI direction surge.
    """
    def __init__(
        self,
        symbol: str,
        oms: HyperliquidOMS,
        branching_threshold: float = 0.95,
        ofi_threshold: float = 5.0,
        bet_size_usd: float = 1000.0
    ):
        self.symbol = symbol
        self.oms = oms
        self.branching_threshold = branching_threshold
        self.ofi_threshold = ofi_threshold
        self.bet_size_usd = bet_size_usd
        self.hawkes = StreamingHawkesProcess(mu=0.1, alpha=0.5, beta=1.0)
        self.latest_trade_ts = 0.0

    def on_trade(self, timestamp_ms: int, price: float, volume: float, side: int) -> Optional[Dict[str, Any]]:
        t_sec = timestamp_ms / 1000.0
        self.hawkes.add_event(t_sec)
        self.latest_trade_ts = t_sec
        return None

    def on_l2_update(self, mid_price: float, ofi: float) -> Optional[Dict[str, Any]]:
        if self.latest_trade_ts == 0.0:
            return None
            
        intensity, branching_eta = self.hawkes.get_intensity_and_branching(self.latest_trade_ts)
        
        # Check cascade condition
        if branching_eta >= self.branching_threshold and abs(ofi) >= self.ofi_threshold:
            trade_side = 1 if ofi > 0 else -1
            size = self.bet_size_usd / mid_price
            
            res = self.oms.submit_order(
                symbol=self.symbol,
                side=trade_side,
                size=size,
                price=mid_price,
                order_type="market"
            )
            return {"strategy": "cascade_momentum", "signal": trade_side, "branching_eta": branching_eta, "result": res}
            
        return None