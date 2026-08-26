"""
Avellaneda-Stoikov High-Frequency Market Making (Cartea et al. Ch 10)
"""

import numpy as np
from typing import Tuple


def avellaneda_stoikov_quotes(
    mid_price: float,
    current_inventory_q: float,
    volatility_sigma: float,
    gamma_risk_aversion: float,
    k_order_intensity: float,
    time_remaining_t: float
) -> Tuple[float, float, float, float]:
    """
    Computes reservation price, optimal bid half-spread, optimal ask half-spread, and target quote prices.
    
    r(s, q, t) = s - q * gamma * sigma^2 * (T - t)
    delta_b = (1/gamma) * ln(1 + gamma/k) + ((2q + 1)/2) * gamma * sigma^2 * (T - t)
    delta_a = (1/gamma) * ln(1 + gamma/k) - ((2q - 1)/2) * gamma * sigma^2 * (T - t)
    """
    assert gamma_risk_aversion > 0, "Risk aversion gamma must be positive"
    assert k_order_intensity > 0, "Order intensity k must be positive"
    
    var_term = gamma_risk_aversion * (volatility_sigma ** 2) * max(0.0, time_remaining_t)
    res_price = mid_price - current_inventory_q * var_term
    
    base_spread = (1.0 / gamma_risk_aversion) * np.log(1.0 + gamma_risk_aversion / k_order_intensity)
    
    delta_b = base_spread + ((2.0 * current_inventory_q + 1.0) / 2.0) * var_term
    delta_a = base_spread - ((2.0 * current_inventory_q - 1.0) / 2.0) * var_term
    
    bid_quote = mid_price - delta_b
    ask_quote = mid_price + delta_a
    
    return res_price, delta_b, delta_a, (bid_quote, ask_quote)