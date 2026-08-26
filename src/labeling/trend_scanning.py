"""
Trend-Scanning Labeling Method (ML for Asset Managers, Ch 5)
"""

import pandas as pd
import numpy as np
from typing import List, Tuple, Dict


def trend_scanning_labels(
    price_series: pd.Series,
    horizons: List[int] = [5, 10, 15, 20, 30],
    min_t_stat: float = 2.0
) -> pd.DataFrame:
    """
    Computes Trend-Scanning labels by selecting the horizon L that maximizes the absolute t-statistic of linear trend.
    Returns: DataFrame with ['t_stat', 'label', 'optimal_horizon', 'return']
    """
    prices = price_series.dropna().values
    dates = price_series.dropna().index
    n = len(prices)
    max_h = max(horizons)
    
    records = []
    
    for i in range(n - max_h):
        best_t = 0.0
        best_h = horizons[0]
        best_ret = 0.0
        
        for h in horizons:
            y = prices[i : i + h + 1]
            x = np.arange(h + 1)
            # OLS regression: y = alpha + beta * x
            A = np.vstack([np.ones(h + 1), x]).T
            res = np.linalg.lstsq(A, y, rcond=None)
            alpha, beta = res[0]
            
            # Standard error of beta
            residuals = y - (alpha + beta * x)
            sse = np.sum(residuals ** 2)
            s_sq = sse / max(1, h - 1)
            se_beta = np.sqrt(s_sq / np.sum((x - np.mean(x)) ** 2))
            
            t_stat = beta / max(1e-6, se_beta)
            if abs(t_stat) > abs(best_t):
                best_t = t_stat
                best_h = h
                best_ret = (prices[i + h] / prices[i]) - 1.0
                
        label = 1 if best_t >= min_t_stat else (-1 if best_t <= -min_t_stat else 0)
        records.append({
            "t0": dates[i],
            "t1": dates[i + best_h],
            "t_stat": best_t,
            "label": label,
            "optimal_horizon": best_h,
            "return": best_ret
        })
        
    df_out = pd.DataFrame(records).set_index("t0")
    return df_out