"""
Cointegration & Mean-Reversion Half-Life (Chan, Algorithmic Trading Ch 2)
"""

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint
from typing import Tuple, Dict, Any


def calculate_half_life(spread: pd.Series) -> float:
    """
    Computes Ornstein-Uhlenbeck half-life of mean-reversion tau_{1/2} = -ln(2) / lambda.
    dz_t = lambda * z_{t-1} + mu + eps
    """
    z = spread.dropna().values
    n = len(z)
    assert n > 10, "Need at least 10 points to compute half-life"
    
    z_lag = z[:-1]
    dz = z[1:] - z_lag
    
    A = np.vstack([z_lag, np.ones(len(z_lag))]).T
    res = np.linalg.lstsq(A, dz, rcond=None)
    lam, mu = res[0]
    
    if lam >= 0:
        return np.inf
        
    half_life = -np.log(2.0) / lam
    return float(half_life)


def engle_granger_cointegration(
    series_y: pd.Series,
    series_x: pd.Series
) -> Dict[str, Any]:
    """
    Runs Engle-Granger two-step cointegration test.
    """
    y = series_y.dropna()
    x = series_x.dropna()
    aligned = pd.concat([y, x], axis=1).dropna()
    
    score, p_value, _ = coint(aligned.iloc[:, 0], aligned.iloc[:, 1])
    
    A = np.vstack([aligned.iloc[:, 1].values, np.ones(len(aligned))]).T
    beta, alpha = np.linalg.lstsq(A, aligned.iloc[:, 0].values, rcond=None)[0]
    
    spread = aligned.iloc[:, 0] - beta * aligned.iloc[:, 1] - alpha
    half_life = calculate_half_life(spread)
    
    return {
        "coint_t_stat": float(score),
        "p_value": float(p_value),
        "is_cointegrated": bool(p_value < 0.05),
        "static_beta": float(beta),
        "static_alpha": float(alpha),
        "half_life": float(half_life)
    }