"""
Symmetric CUSUM Filter (Advances in Financial Machine Learning, Snippet 2.4 & Section 2.5.2.1)

Quality-control filter designed to detect structural shifts in a target series away from
a mean value and sample informational events without redundant noise.
"""

from typing import List, Union
import numpy as np
import pandas as pd


def get_daily_volatility(
    close: pd.Series,
    span: int = 100
) -> pd.Series:
    """
    Computes daily volatility (rolling exponentially weighted standard deviation of log returns)
    used to scale the CUSUM threshold dynamically.
    """
    # Daily returns
    df0 = close.index.searchsorted(close.index - pd.Timedelta(days=1))
    df0 = df0[df0 > 0]
    df0 = pd.Series(
        close.index[df0 - 1],
        index=close.index[close.shape[0] - df0.shape[0]:]
    )
    df0 = close.loc[df0.index] / close.loc[df0.values].values - 1  # Daily returns
    df0 = df0.ewm(span=span).std()
    return df0


def get_cusum_events(
    series: pd.Series,
    h: Union[float, pd.Series]
) -> pd.DatetimeIndex:
    """
    Symmetric CUSUM Filter (Snippet 2.4).
    
    Parameters:
    - series: Target price/log-price series with DatetimeIndex
    - h: Threshold scalar or dynamic threshold series matching series index.
         When dynamic, h is typically alpha * sigma_t.
         
    Returns:
    - pd.DatetimeIndex: Timestamps where the CUSUM filter triggered.
    """
    t_events = []
    s_pos = 0.0
    s_neg = 0.0
    diff = series.diff().dropna()
    
    is_series_h = isinstance(h, pd.Series)

    for i in diff.index:
        threshold = float(h.loc[i]) if is_series_h else float(h)
        if np.isnan(threshold) or threshold <= 0:
            continue

        d = float(diff.loc[i])
        s_pos = max(0.0, s_pos + d)
        s_neg = min(0.0, s_neg + d)

        if s_neg < -threshold:
            s_neg = 0.0
            t_events.append(i)
        elif s_pos > threshold:
            s_pos = 0.0
            t_events.append(i)

    return pd.DatetimeIndex(t_events)
