"""
Square-Root Law of Market Impact & Slippage Modeling (Trades, Quotes & Prices, Ch 12)
"""

import numpy as np
from typing import Union


def square_root_price_impact(
    order_size_q: Union[float, np.ndarray],
    adv_volume_v: float,
    daily_volatility: float,
    y_constant: float = 0.6
) -> Union[float, np.ndarray]:
    """
    Computes peak expected market price impact I_peak(Q) = Y * sigma * sqrt(Q / V).
    """
    assert adv_volume_v > 0, "ADV volume must be positive"
    participation = np.maximum(0.0, order_size_q) / adv_volume_v
    return y_constant * daily_volatility * np.sqrt(participation)


def expected_slippage_cost(
    order_size_q: Union[float, np.ndarray],
    adv_volume_v: float,
    daily_volatility: float,
    y_constant: float = 0.6
) -> Union[float, np.ndarray]:
    """
    Expected execution shortfall / slippage cost C = 0.5 * I_peak(Q).
    """
    return 0.5 * square_root_price_impact(order_size_q, adv_volume_v, daily_volatility, y_constant)