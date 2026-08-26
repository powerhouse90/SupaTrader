"""
Daily and High-Frequency Volatility Estimation (AFML Snippet 3.1)
"""

import pandas as pd
import numpy as np


def get_daily_vol(close: pd.Series, span: int = 100) -> pd.Series:
    """
    Computes daily volatility (EWMA standard deviation of returns) reindexed to close timestamps.
    """
    df0 = close.index.searchsorted(close.index - pd.Timedelta(days=1))
    df0 = df0[df0 > 0]
    df0 = pd.Series(
        close.index[df0 - 1],
        index=close.index[close.shape[0] - df0.shape[0]:]
    )
    # Return calculation
    df0 = close.loc[df0.index] / close.loc[df0.values].values - 1.0
    vol = df0.ewm(span=span).std()
    return vol.reindex(close.index).ffill().bfill()