"""
Intraday Seasonality & Diurnal U-Curve Modeling (Cartea et al. Ch 4)
"""

import numpy as np
import pandas as pd
from typing import Tuple


def compute_diurnal_volume_profile(
    df_bars: pd.DataFrame,
    timestamp_col: str = "timestamp_open",
    volume_col: str = "volume",
    time_bin_minutes: int = 60
) -> pd.Series:
    """
    Computes normalized average diurnal volume curve phi(t) across intraday time bins.
    Mean of phi(t) across day equals 1.0.
    """
    df = df_bars.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        dt_idx = pd.to_datetime(df[timestamp_col], unit='ms' if df[timestamp_col].max() > 1e11 else 's')
    else:
        dt_idx = df.index
        
    df['minute_of_day'] = dt_idx.hour * 60 + dt_idx.minute
    df['time_bin'] = df['minute_of_day'] // time_bin_minutes
    
    bin_mean = df.groupby('time_bin')[volume_col].mean()
    overall_mean = bin_mean.mean() if bin_mean.mean() > 0 else 1.0
    phi = bin_mean / overall_mean
    return phi


def deseasonalize_volume(
    volume_series: pd.Series,
    diurnal_phi: pd.Series,
    time_bin_minutes: int = 60
) -> pd.Series:
    """
    Deseasonalizes raw volume by dividing by diurnal curve phi(t).
    """
    dt_idx = volume_series.index
    bin_id = (dt_idx.hour * 60 + dt_idx.minute) // time_bin_minutes
    phi_mapped = bin_id.map(diurnal_phi).fillna(1.0)
    return volume_series / phi_mapped