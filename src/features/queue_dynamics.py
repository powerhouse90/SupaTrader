"""
Queue Depletion & Santa Fe LOB Model (Trades, Quotes & Prices, Ch 5 & 8)
"""

import numpy as np


def expected_queue_depletion_time(
    queue_size_q0: float,
    market_order_rate_mu: float,
    cancellation_rate_nu0: float
) -> float:
    """
    Computes expected time to queue depletion T_deplete(q0) = (1/nu0) * ln(1 + nu0 * q0 / mu).
    """
    assert market_order_rate_mu > 0, "Market order rate must be positive"
    if cancellation_rate_nu0 <= 0:
        return queue_size_q0 / market_order_rate_mu
    return float((1.0 / cancellation_rate_nu0) * np.log(1.0 + (cancellation_rate_nu0 * queue_size_q0) / market_order_rate_mu))


def santa_fe_equilibrium_spread(
    limit_placement_rate_alpha: float,
    market_order_rate_mu: float,
    cancellation_rate_delta: float
) -> float:
    """
    Computes stationary bid-ask spread in tick units from the Santa Fe Zero-Intelligence Model (Ch 8).
    S_SF = (mu / alpha) * ln(1 + alpha / delta)
    """
    assert limit_placement_rate_alpha > 0 and cancellation_rate_delta > 0
    return float((market_order_rate_mu / limit_placement_rate_alpha) * np.log(1.0 + limit_placement_rate_alpha / cancellation_rate_delta))