"""
Bet Sizing & Portfolio Allocation (AFML Chapter 10)
"""

import pandas as pd
import numpy as np
from scipy.stats import norm
from typing import Optional, Union


def get_bet_size(
    prob: Union[float, pd.Series, np.ndarray],
    p_null: float = 0.5,
    step_size: Optional[float] = None
) -> Union[float, pd.Series, np.ndarray]:
    """
    Maps meta-model predicted probability of profit into a continuous bet size m in [-1, 1] (Snippet 10.1).
    m = 2 * Phi( (p - p_null) / sqrt(p * (1 - p)) ) - 1
    """
    p = np.clip(prob, 1e-4, 1.0 - 1e-4)
    z = (p - p_null) / np.sqrt(p * (1.0 - p))
    m = 2.0 * norm.cdf(z) - 1.0
    
    if step_size is not None and step_size > 0:
        m = np.round(m / step_size) * step_size
        
    return m


def get_active_bet_sizes(
    events: pd.DataFrame,
    close_idx: pd.DatetimeIndex,
    step_size: Optional[float] = None
) -> pd.Series:
    """
    Computes average active bet size across overlapping events at each bar timestamp (Snippet 10.2).
    events must have:
    - index: start timestamp t0
    - t1: end timestamp
    - prob: predicted probability of win
    - side: directional recommendation (1 or -1)
    """
    active_m = pd.Series(0.0, index=close_idx)
    concurrency = pd.Series(0, index=close_idx)
    
    for t0, row in events.iterrows():
        t1 = row['t1']
        prob = row['prob']
        side = row.get('side', 1.0)
        
        raw_size = get_bet_size(prob) * side
        active_m.loc[t0:t1] += raw_size
        concurrency.loc[t0:t1] += 1
        
    with np.errstate(divide='ignore', invalid='ignore'):
        avg_m = np.where(concurrency > 0, active_m / concurrency, 0.0)
        
    if step_size is not None and step_size > 0:
        avg_m = np.round(avg_m / step_size) * step_size
        
    return pd.Series(avg_m, index=close_idx)


def continuous_kelly_size(
    win_prob: float,
    win_loss_ratio: float,
    fractional_kelly: float = 0.5
) -> float:
    """
    Continuous Kelly Criterion bet size scaled by fractional safety multiplier.
    f* = (p * b - q) / b = p - (1 - p) / b
    """
    p = float(win_prob)
    q = 1.0 - p
    b = float(win_loss_ratio)
    assert b > 0, "Win-loss ratio must be positive"
    
    kelly_f = p - (q / b)
    # Clip negative leverage and scale by safety factor
    size = max(0.0, kelly_f) * fractional_kelly
    return min(1.0, size)