"""
GARCH(1,1) & GJR-GARCH Volatility Forecasting (Tsay, Financial Time Series Ch 3)
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from typing import Tuple, Dict, Any


def fit_garch11(returns: pd.Series) -> Dict[str, float]:
    """
    Fits GARCH(1,1) model via Maximum Likelihood Estimation.
    sigma_t^2 = omega + alpha * a_{t-1}^2 + beta * sigma_{t-1}^2
    """
    r = returns.dropna().values
    n = len(r)
    assert n > 20, "Need at least 20 observations for GARCH fit"
    
    mean_r = np.mean(r)
    a = r - mean_r
    init_var = np.var(a)
    
    # Loss function: Negative Log-Likelihood
    def nll(params):
        omega, alpha, beta = params
        if omega <= 0 or alpha < 0 or beta < 0 or (alpha + beta) >= 0.999:
            return 1e10
            
        sigma_sq = np.zeros(n)
        sigma_sq[0] = init_var
        
        for t in range(1, n):
            sigma_sq[t] = omega + alpha * (a[t - 1] ** 2) + beta * sigma_sq[t - 1]
            
        sigma_sq = np.maximum(1e-8, sigma_sq)
        ll = -0.5 * np.sum(np.log(2.0 * np.pi) + np.log(sigma_sq) + (a ** 2) / sigma_sq)
        return -ll

    init_params = [init_var * 0.05, 0.10, 0.85]
    bounds = [(1e-6, None), (0.0, 0.99), (0.0, 0.99)]
    
    res = minimize(nll, init_params, method='L-BFGS-B', bounds=bounds)
    omega, alpha, beta = res.x
    
    # Generate conditional volatility series
    sigma_sq = np.zeros(n)
    sigma_sq[0] = init_var
    for t in range(1, n):
        sigma_sq[t] = omega + alpha * (a[t - 1] ** 2) + beta * sigma_sq[t - 1]
        
    long_run_var = omega / max(1e-4, (1.0 - alpha - beta))
    
    return {
        "omega": float(omega),
        "alpha": float(alpha),
        "beta": float(beta),
        "long_run_vol": float(np.sqrt(long_run_var)),
        "current_vol": float(np.sqrt(sigma_sq[-1])),
        "vol_series": pd.Series(np.sqrt(sigma_sq), index=returns.dropna().index)
    }