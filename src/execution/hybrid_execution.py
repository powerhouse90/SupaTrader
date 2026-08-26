"""
Hybrid Limit vs Market Order Execution Engine (Cartea et al. Ch 8 & 9)
"""

import numpy as np
from typing import Tuple, Dict, Any


def decide_order_type(
    spread: float,
    order_size: float,
    temp_impact_eta: float,
    limit_half_spread: float,
    adverse_selection_cost: float,
    maker_rebate_fee: float = -0.0002,
    taker_fee: float = 0.0005
) -> Dict[str, Any]:
    """
    Determines whether to execute via Passive Maker Limit Order or Aggressive Taker Market Order.
    """
    taker_cost = 0.5 * spread + temp_impact_eta * order_size + taker_fee
    maker_cost = limit_half_spread + adverse_selection_cost + maker_rebate_fee
    
    use_limit_order = maker_cost < taker_cost
    
    return {
        "use_limit_order": bool(use_limit_order),
        "maker_expected_cost": float(maker_cost),
        "taker_expected_cost": float(taker_cost),
        "cost_savings": float(taker_cost - maker_cost)
    }


def pov_execution_schedule(
    total_shares_q: float,
    expected_market_volumes: np.ndarray,
    target_pov_rate: float = 0.10
) -> np.ndarray:
    """
    Generates Percentage of Volume (POV) trade slices matching market volume.
    nu_t = (rho / (1 - rho)) * V_t
    """
    assert 0.0 < target_pov_rate < 1.0, "POV rate must be between 0 and 1"
    ratio = target_pov_rate / (1.0 - target_pov_rate)
    target_trades = expected_market_volumes * ratio
    
    total_target = np.sum(target_trades)
    if total_target > 0:
        return target_trades * (total_shares_q / total_target)
    return np.full(len(expected_market_volumes), total_shares_q / len(expected_market_volumes))