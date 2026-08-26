"""
Sample Weights, Concurrency & Time-Decay (AFML Chapter 4)
"""

import pandas as pd
import numpy as np


def num_co_events(
    close_idx: pd.DatetimeIndex,
    t1: pd.Series
) -> pd.Series:
    """
    Computes the number of concurrent events active at each bar timestamp (Snippet 4.1).
    """
    t1 = t1.dropna()
    # Indicator array over close index
    counts = pd.Series(0, index=close_idx)
    for t0, end_t in t1.items():
        if pd.notna(t0) and pd.notna(end_t):
            counts.loc[t0:end_t] += 1
    return counts


def sample_tw(
    t1: pd.Series,
    co_events: pd.Series
) -> pd.Series:
    """
    Derives average uniqueness of each label over its lifespan (Snippet 4.2).
    """
    t1 = t1.dropna()
    weights = pd.Series(index=t1.index, dtype=float)
    for t0, end_t in t1.items():
        span = co_events.loc[t0:end_t]
        if len(span) > 0 and (span > 0).any():
            weights.loc[t0] = (1.0 / span[span > 0]).mean()
        else:
            weights.loc[t0] = 1.0
    return weights.dropna()


def sample_return_attribution(
    t1: pd.Series,
    co_events: pd.Series,
    close: pd.Series
) -> pd.Series:
    """
    Derives sample weights scaled by absolute log-return attribution divided by concurrency (Snippet 4.10).
    """
    ret = np.log(close).diff().abs()
    t1 = t1.dropna()
    weights = pd.Series(index=t1.index, dtype=float)
    
    for t0, end_t in t1.items():
        r_slice = ret.loc[t0:end_t]
        c_slice = co_events.loc[t0:end_t]
        if len(r_slice) > 0 and len(c_slice) > 0:
            weights.loc[t0] = (r_slice / c_slice).sum()
        else:
            weights.loc[t0] = 0.0
            
    # Normalize so weights sum to number of observations
    total_w = weights.sum()
    if total_w > 0:
        weights = weights * (len(weights) / total_w)
    return weights


def get_time_decay(
    tw: pd.Series,
    clf_last_w: float = 1.0
) -> pd.Series:
    """
    Applies piecewise-linear time decay to sample uniqueness weights (Snippet 4.11).
    clf_last_w in [0, 1]: oldest observation gets clf_last_w, newest gets 1.0.
    """
    sorted_tw = tw.sort_index()
    cum_uniqueness = sorted_tw.cumsum()
    total_u = cum_uniqueness.iloc[-1] if len(cum_uniqueness) > 0 else 1.0
    
    if clf_last_w >= 0:
        slope = (1.0 - clf_last_w) / max(total_u, 1e-6)
    else:
        slope = 1.0 / ((clf_last_w + 1.0) * max(total_u, 1e-6))
        
    decay_w = clf_last_w + slope * cum_uniqueness
    decay_w = decay_w.clip(lower=0.0)
    return decay_w.reindex(tw.index)