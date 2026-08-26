"""
MRR (Madhavan-Richardson-Roomans) Spread Decomposition (Trades, Quotes & Prices, Ch 16)
"""

import numpy as np
import pandas as pd
from typing import Dict


def fit_mrr_model(
    price_diffs: pd.Series,
    trade_signs: pd.Series
) -> Dict[str, float]:
    """
    Estimates the structural MRR model decomposing bid-ask spread into:
    - theta: Adverse selection / Private information component
    - phi: Order processing / Clearing mechanical cost
    - rho: First-order order flow autocorrelation
    
    dp_t = beta1 * eps_t + beta2 * eps_{t-1} + u_t
    where beta1 = phi + theta, beta2 = -(phi + rho * theta)
    """
    dp = price_diffs.dropna().values
    eps = trade_signs.dropna().values
    min_len = min(len(dp), len(eps))
    dp, eps = dp[:min_len], eps[:min_len]
    
    eps_curr = eps[1:]
    eps_prev = eps[:-1]
    dp_curr = dp[1:]
    
    rho = float(np.corrcoef(eps_curr, eps_prev)[0, 1])
    
    X = np.vstack([eps_curr, eps_prev]).T
    res = np.linalg.lstsq(X, dp_curr, rcond=None)
    beta1, beta2 = res[0]
    
    denom = 1.0 - rho if abs(1.0 - rho) > 1e-4 else 1e-4
    theta = max(0.0, (beta1 + beta2) / denom)
    phi = max(0.0, beta1 - theta)
    total_spread = max(1e-4, 2.0 * (phi + theta))
    
    return {
        "adverse_selection_theta": float(theta),
        "order_processing_phi": float(phi),
        "order_sign_autocorr_rho": float(rho),
        "estimated_spread": float(total_spread)
    }