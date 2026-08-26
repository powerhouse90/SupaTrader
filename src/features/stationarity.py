"""
Fractionally Differentiated Features (AFML Chapter 5)
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller
from typing import Tuple, Dict, Any


def get_fractional_weights(
    d: float,
    size: int,
    threshold: float = 1e-4
) -> np.ndarray:
    """
    Generates fractional differencing weights via binomial expansion (Snippet 5.1).
    w_0 = 1.0, w_k = -w_{k-1} / k * (d - k + 1)
    """
    w = [1.0]
    for k in range(1, size):
        w_k = -w[-1] / k * (d - k + 1)
        if abs(w_k) < threshold:
            break
        w.append(w_k)
    return np.array(w, dtype=float)


def frac_diff_ffd(
    series: pd.Series,
    d: float,
    threshold: float = 1e-4
) -> pd.Series:
    """
    Fixed-width Window Fractional Differentiation (Snippet 5.3).
    Preserves memory while achieving stationarity.
    """
    weights = get_fractional_weights(d, size=len(series), threshold=threshold)
    w_len = len(weights)
    
    # Reverse weights for convolution/dot product
    w_rev = weights[::-1]
    
    values = series.values
    out_values = np.full(len(series), np.nan)
    
    for i in range(w_len - 1, len(series)):
        window = values[i - w_len + 1 : i + 1]
        out_values[i] = np.dot(w_rev, window)
        
    return pd.Series(out_values, index=series.index, name=f"{series.name}_ffd_{d:.2f}")


def find_min_d(
    series: pd.Series,
    d_range: np.ndarray = np.linspace(0.0, 1.0, 21),
    p_value_threshold: float = 0.05,
    threshold: float = 1e-4
) -> Tuple[float, pd.DataFrame]:
    """
    Finds the minimum fractional difference parameter d* such that the ADF test p-value < threshold (Snippet 5.4).
    """
    records = []
    clean_series = series.dropna()
    min_d_star = 1.0
    found = False
    
    for d in d_range:
        fd = frac_diff_ffd(clean_series, d, threshold=threshold).dropna()
        if len(fd) < 30:
            continue
            
        adf_res = adfuller(fd, maxlag=1, regression='c', autolag=None)
        p_val = adf_res[1]
        stat = adf_res[0]
        
        # Pearson correlation with original price series
        aligned_orig = clean_series.loc[fd.index]
        corr = float(np.corrcoef(aligned_orig, fd)[0, 1])
        
        records.append({
            "d": d,
            "adf_stat": stat,
            "p_value": p_val,
            "correlation": corr
        })
        
        if p_val <= p_value_threshold and not found:
            min_d_star = d
            found = True
            
    df_results = pd.DataFrame(records)
    return min_d_star, df_results