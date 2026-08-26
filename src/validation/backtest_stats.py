"""
Backtest Statistics, PSR & Deflated Sharpe Ratio (AFML Chapter 14)
"""

import pandas as pd
import numpy as np
from scipy.stats import norm, skew, kurtosis
from typing import Tuple, Dict, Any, Optional


def get_psr(
    returns: pd.Series,
    benchmark_sr: float = 0.0
) -> float:
    """
    Computes Probabilistic Sharpe Ratio (PSR) adjusted for skewness and kurtosis (Snippet 14.5).
    """
    r = returns.dropna()
    t = len(r)
    if t < 5:
        return 0.5
        
    mean = r.mean()
    std = r.std()
    if std <= 0:
        return 0.0
        
    sr = mean / std
    sk = float(skew(r))
    kt = float(kurtosis(r, fisher=False))  # Pearson kurtosis (normal = 3)
    
    denom = np.sqrt(1.0 - sk * sr + ((kt - 1.0) / 4.0) * (sr ** 2))
    if denom <= 0:
        return 0.5
        
    z = (sr - benchmark_sr) * np.sqrt(t - 1.0) / denom
    return float(norm.cdf(z))


def get_dsr(
    returns: pd.Series,
    num_trials: int = 1,
    var_sr_trials: float = 0.0
) -> float:
    """
    Computes Deflated Sharpe Ratio (DSR) penalizing multiple testing data mining.
    """
    if num_trials <= 1 or var_sr_trials <= 0:
        return get_psr(returns, benchmark_sr=0.0)
        
    gamma = 0.5772156649015328606  # Euler-Mascheroni constant
    z1 = norm.ppf(1.0 - 1.0 / num_trials)
    z2 = norm.ppf(1.0 - 1.0 / (num_trials * np.e))
    
    sr_0 = np.sqrt(var_sr_trials) * ((1.0 - gamma) * z1 + gamma * z2)
    return get_psr(returns, benchmark_sr=sr_0)


def get_hhi(returns: pd.Series) -> float:
    """
    Herfindahl-Hirschman Index (HHI) of return concentration (Snippet 14.3).
    HHI close to 0 indicates well-distributed returns; HHI close to 1 indicates concentration.
    """
    r = returns.dropna()
    abs_r = r.abs()
    sum_abs = abs_r.sum()
    if sum_abs == 0:
        return 0.0
    return float((r ** 2).sum() / (sum_abs ** 2))


def get_drawdown_series(prices_or_equity: pd.Series) -> Tuple[pd.Series, float, int]:
    """
    Computes Drawdown series, Maximum Drawdown, and Max Time Under Water (TuW) in bars.
    """
    hwm = prices_or_equity.cummax()
    dd = (prices_or_equity - hwm) / hwm
    max_dd = float(dd.min())
    
    # Time Under Water (TuW)
    is_underwater = dd < 0
    tuw = 0
    max_tuw = 0
    for under in is_underwater:
        if under:
            tuw += 1
            max_tuw = max(max_tuw, tuw)
        else:
            tuw = 0
            
    return dd, max_dd, max_tuw