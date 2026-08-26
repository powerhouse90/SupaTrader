"""
Ornstein-Uhlenbeck Process Calibration & Statistical Arbitrage (Cartea et al. Ch 11)
"""

import pandas as pd
import numpy as np
from typing import Dict, Any


def fit_ou_process(
    spread_series: pd.Series,
    dt: float = 1.0
) -> Dict[str, float]:
    """
    Calibrates Ornstein-Uhlenbeck process parameters: dX_t = theta * (mu - X_t) dt + sigma * dW_t
    using discrete AR(1) linear regression.
    """
    x = spread_series.dropna().values
    n = len(x)
    assert n > 10, "Need at least 10 observations to fit OU process"
    
    x_lag = x[:-1]
    x_curr = x[1:]
    
    # OLS regression: x_t = a + b * x_{t-1} + eps
    A = np.vstack([np.ones(len(x_lag)), x_lag]).T
    res = np.linalg.lstsq(A, x_curr, rcond=None)
    a, b = res[0]
    
    # Residuals
    residuals = x_curr - (a + b * x_lag)
    sigma_eps = np.std(residuals)
    
    # Bound b in (0, 1) for stationary mean-reversion
    b_clamped = np.clip(b, 1e-4, 0.9999)
    theta = -np.log(b_clamped) / dt
    mu = a / (1.0 - b_clamped)
    sigma_ou = sigma_eps * np.sqrt(-2.0 * np.log(b_clamped) / (dt * (1.0 - b_clamped ** 2)))
    half_life = np.log(2.0) / theta
    
    # Current z-score
    last_val = x[-1]
    z_score = (last_val - mu) / (sigma_ou / np.sqrt(2 * theta))
    
    return {
        "theta": float(theta),
        "mu": float(mu),
        "sigma_ou": float(sigma_ou),
        "half_life": float(half_life),
        "z_score": float(z_score)
    }