"""
Meta-Labeling and Binary Return Bins (AFML Snippet 3.5, 3.7 & 3.8)
"""

import pandas as pd
import numpy as np


def get_bins(
    events: pd.DataFrame,
    close: pd.Series
) -> pd.DataFrame:
    """
    Computes event outcomes and meta-labels (Snippet 3.7).
    
    Returns DataFrame with:
    - ret: Realized return from t0 to t1
    - bin: Binary meta-label (1 if return * side > 0, else 0) or directional sign if no side
    """
    events_ = events.dropna(subset=['t1'])
    if events_.empty:
        return pd.DataFrame(columns=['ret', 'bin', 'trgt', 'side'])
        
    px = events_.index.union(events_['t1'].values).drop_duplicates()
    px = close.reindex(px, method='ffill')
    
    out = pd.DataFrame(index=events_.index)
    out['ret'] = px.loc[events_['t1'].values].values / px.loc[events_.index].values - 1.0
    
    if 'side' in events_:
        # Meta-labeling: bin in {0, 1}
        out['ret'] *= events_['side']
        out['bin'] = np.sign(out['ret']).apply(lambda x: 1 if x > 0 else 0)
    else:
        # Directional labeling: bin in {-1, 0, 1}
        out['bin'] = np.sign(out['ret'])
        
    if 'trgt' in events_:
        out['trgt'] = events_['trgt']
    if 'side' in events_:
        out['side'] = events_['side']
        
    return out


def drop_underpopulated_labels(
    events: pd.DataFrame,
    min_pct: float = 0.05
) -> pd.DataFrame:
    """
    Drops underpopulated label classes with insufficient representation (Snippet 3.8).
    """
    df0 = events.copy()
    while True:
        counts = df0['bin'].value_counts(normalize=True)
        if counts.min() >= min_pct or len(counts) <= 2:
            break
        rare_class = counts.idxmin()
        df0 = df0[df0['bin'] != rare_class]
    return df0