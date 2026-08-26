"""
Strategy Risk & Implied Precision Analytics (AFML Chapter 15)
"""

import numpy as np
from typing import Tuple


def implied_precision(
    target_sr: float,
    win_loss_ratio: float,
    betting_frequency_n: float
) -> float:
    """
    Computes required win rate p* to achieve target annual Sharpe Ratio given win/loss ratio b and frequency n (Snippet 15.3).
    SR = (p * (b + 1) - 1) / ( (b + 1) * sqrt(p * (1 - p)) ) * sqrt(n)
    """
    b = float(win_loss_ratio)
    assert b > 0, "Win/loss ratio must be positive"
    sr_bar = target_sr / np.sqrt(betting_frequency_n)
    
    # Quadratic solution for p
    # let theta = sr_bar * (b + 1)
    # (p(b+1) - 1)^2 = theta^2 * p * (1 - p)
    # p^2 (b+1)^2 - 2p(b+1) + 1 = theta^2 (p - p^2)
    # p^2 ((b+1)^2 + theta^2) - p (2(b+1) + theta^2) + 1 = 0
    A = ((b + 1.0) ** 2) + (sr_bar ** 2) * ((b + 1.0) ** 2)
    B = -(2.0 * (b + 1.0) + (sr_bar ** 2) * ((b + 1.0) ** 2))
    C = 1.0
    
    roots = np.roots([A, B, C])
    valid_p = [r for r in roots if 0.0 < r < 1.0]
    return float(max(valid_p)) if valid_p else 0.5


def implied_betting_frequency(
    target_sr: float,
    win_loss_ratio: float,
    precision_p: float
) -> float:
    """
    Computes required number of annual independent bets n* given precision p and payout b (Snippet 15.4).
    """
    b = float(win_loss_ratio)
    p = float(precision_p)
    num = (p * (b + 1.0) - 1.0)
    denom = (b + 1.0) * np.sqrt(p * (1.0 - p))
    single_bet_sr = num / denom
    assert single_bet_sr > 0, "Precision is too low to produce positive Sharpe ratio"
    return float((target_sr / single_bet_sr) ** 2)