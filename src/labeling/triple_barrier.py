"""
Triple-Barrier Method & Event Time-of-Touch Resolution (AFML Snippets 3.2 - 3.4)
"""

from typing import Optional, Tuple
import pandas as pd
import numpy as np


def add_vertical_barrier(
    t_events: pd.DatetimeIndex,
    close: pd.Series,
    num_days: float = 1.0,
    time_delta: Optional[pd.Timedelta] = None
) -> pd.Series:
    """
    Computes vertical barrier timestamp t1 for each event t0 in t_events (Snippet 3.4).
    """
    delta = time_delta if time_delta is not None else pd.Timedelta(days=num_days)
    target_times = t_events + delta
    idx = close.index.searchsorted(target_times)
    idx = np.clip(idx, 0, len(close) - 1)
    t1 = pd.Series(close.index[idx], index=t_events)
    # Ensure vertical barrier timestamp is strictly after event timestamp
    t1 = t1[t1 > t_events]
    return t1


def apply_pt_sl_on_t1(
    close: pd.Series,
    events: pd.DataFrame,
    pt_sl: Tuple[float, float]
) -> pd.DataFrame:
    """
    Applies profit taking and stop loss thresholds to determine the exact first touch timestamp.
    (AFML Snippet 3.2)
    
    events must contain:
    - index: t0 (event start time)
    - t1: vertical barrier timestamp
    - trgt: target volatility multiplier sigma_t0
    - side: position side (1 for long, -1 for short)
    """
    out = events[['t1']].copy()
    
    pt = pt_sl[0] * events['trgt'] if pt_sl[0] > 0 else pd.Series(np.nan, index=events.index)
    sl = -pt_sl[1] * events['trgt'] if pt_sl[1] > 0 else pd.Series(np.nan, index=events.index)
    
    for loc, t1 in events['t1'].items():
        price_slice = close.loc[loc:t1]
        side = events.at[loc, 'side'] if 'side' in events.columns else 1.0
        # Return path scaled by trade side
        returns = (price_slice / close.loc[loc] - 1.0) * side
        
        earliest_sl = returns[returns < sl.loc[loc]].index.min() if not np.isnan(sl.loc[loc]) else None
        earliest_pt = returns[returns > pt.loc[loc]].index.min() if not np.isnan(pt.loc[loc]) else None
        
        # Determine which barrier was touched first
        touches = [t for t in (earliest_sl, earliest_pt, t1) if t is not None and pd.notna(t)]
        if touches:
            out.at[loc, 't1'] = min(touches)
            
    return out


def get_events(
    close: pd.Series,
    t_events: pd.DatetimeIndex,
    pt_sl: Tuple[float, float],
    target: pd.Series,
    min_ret: float = 0.0,
    vertical_barrier: Optional[pd.Series] = None,
    side: Optional[pd.Series] = None
) -> pd.DataFrame:
    """
    Master function to get triple barrier events (AFML Snippet 3.3 & 3.6).
    """
    # 1. Filter events by minimum target volatility
    trgt = target.reindex(t_events).dropna()
    trgt = trgt[trgt > min_ret]
    valid_events = trgt.index
    
    # 2. Get vertical barrier
    if vertical_barrier is None:
        t1 = pd.Series(pd.NaT, index=valid_events)
    else:
        t1 = vertical_barrier.reindex(valid_events)
        
    # 3. Form events DataFrame
    if side is None:
        side_ = pd.Series(1.0, index=valid_events)
        pt_sl_ = pt_sl
    else:
        side_ = side.reindex(valid_events)
        pt_sl_ = pt_sl
        
    events = pd.DataFrame({
        't1': t1,
        'trgt': trgt,
        'side': side_
    }, index=valid_events)
    
    # 4. Resolve first touch time
    events_touched = apply_pt_sl_on_t1(close, events, pt_sl_)
    events['t1'] = events_touched['t1']
    return events