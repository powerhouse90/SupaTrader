"""
Structural Breaks & Supremum ADF Bubble Detection (AFML Chapter 17)
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller
from typing import Tuple


def get_sadf_series(
    series: pd.Series,
    min_window: int = 20,
    lags: int = 1
) -> pd.Series:
    """
    Computes Supremum Augmented Dickey-Fuller (SADF) statistic series to detect explosive bubbles (Snippet 17.1).
    SADF_t = sup_{r1 in [0, t - min_window]} ADF_{r1, t}
    """
    values = series.dropna().values
    n = len(values)
    sadf_stats = np.full(n, np.nan)
    
    for t in range(min_window, n):
        max_stat = -np.inf
        # Test expanding and rolling sub-windows ending at t
        for start_idx in range(0, t - min_window + 1, max(1, (t - min_window) // 5)):
            slice_data = values[start_idx : t + 1]
            try:
                adf_res = adfuller(slice_data, maxlag=lags, regression='ct', autolag=None)
                stat = adf_res[0]
                max_stat = max(max_stat, stat)
            except Exception:
                continue
        sadf_stats[t] = max_stat if max_stat > -np.inf else np.nan
        
    return pd.Series(sadf_stats, index=series.index, name="SADF")