"""
Propagator Model of Transient Price Impact (Trades, Quotes & Prices, Ch 13 & 14)
"""

import numpy as np
import pandas as pd
from typing import Optional


def power_law_propagator_kernel(
    max_lag: int,
    gamma_decay: float = 0.25,
    gamma_0: float = 1.0,
    tau_0: float = 1.0
) -> np.ndarray:
    """
    Computes transient impact propagator kernel G(tau) = Gamma_0 / (1 + tau / tau_0)^gamma_decay.
    """
    taus = np.arange(max_lag)
    return gamma_0 / ((1.0 + taus / tau_0) ** gamma_decay)


def simulate_propagator_price(
    trade_signs: np.ndarray,
    trade_volumes: np.ndarray,
    kernel_decay: float = 0.25,
    gamma_0: float = 1.0,
    p0: float = 100.0,
    noise_sigma: float = 0.01
) -> np.ndarray:
    """
    Simulates price trajectory driven by persistent order flow using the Propagator Model:
    P_t = P_0 + sum_{s < t} G(t - s) * (epsilon_s * v_s) + eta_t
    """
    n = len(trade_signs)
    prices = np.full(n, p0)
    g_kernel = power_law_propagator_kernel(max_lag=n, gamma_decay=kernel_decay, gamma_0=gamma_0)
    
    signed_flow = trade_signs * trade_volumes
    
    for t in range(1, n):
        impact = np.dot(g_kernel[1 : t + 1], signed_flow[:t][::-1])
        prices[t] = p0 + impact + np.random.normal(0, noise_sigma)
        
    return prices