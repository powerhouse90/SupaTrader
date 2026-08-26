"""
Volatility Signature Plots & Epps Effect (Trades, Quotes & Prices, Ch 2)
"""

import numpy as np
import pandas as pd
from typing import Dict, List


def volatility_signature_plot(
    price_series: pd.Series,
    lags: List[int] = [1, 2, 5, 10, 20, 50, 100]
) -> pd.DataFrame:
    """
    Computes annualized realized variance V(tau) across sampling lags tau (Snippet 2.1).
    Reveals microstructure noise at ultra-short lags.
    """
    records = []
    prices = price_series.dropna().values
    
    for lag in lags:
        diffs = prices[lag:] - prices[:-lag]
        var_tau = np.mean(diffs ** 2) / lag
        records.append({"lag": lag, "realized_var": float(var_tau)})
        
    return pd.DataFrame(records).set_index("lag")


def epps_effect_correlation(
    price_a: pd.Series,
    price_b: pd.Series,
    lags: List[int] = [1, 2, 5, 10, 20, 50, 100]
) -> pd.DataFrame:
    """
    Computes cross-asset return correlation rho(tau) as a function of sampling lag tau.
    Illustrates correlation collapse at high frequencies (The Epps Effect).
    """
    records = []
    pa = price_a.dropna().values
    pb = price_b.dropna().values
    min_len = min(len(pa), len(pb))
    pa, pb = pa[:min_len], pb[:min_len]
    
    for lag in lags:
        ret_a = pa[lag:] - pa[:-lag]
        ret_b = pb[lag:] - pb[:-lag]
        corr = float(np.corrcoef(ret_a, ret_b)[0, 1])
        records.append({"lag": lag, "correlation": corr})
        
    return pd.DataFrame(records).set_index("lag")