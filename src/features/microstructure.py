"""
Microstructural Features & Spread Estimators (AFML Chapter 19)
"""

import pandas as pd
import numpy as np


def corwin_schultz_spread(
    high: pd.Series,
    low: pd.Series
) -> pd.Series:
    """
    Estimates high-frequency effective bid-ask spread from 2-day High and Low prices (Snippet 19.1).
    """
    h_2d = high.rolling(2).max()
    l_2d = low.rolling(2).min()
    
    gamma = np.log(h_2d / l_2d) ** 2
    beta = (np.log(high / low) ** 2) + (np.log(high.shift(1) / low.shift(1)) ** 2)
    
    denom = 3.0 - 2.0 * np.sqrt(2.0)
    alpha = (np.sqrt(2.0 * beta) - np.sqrt(beta)) / denom - np.sqrt(gamma / denom)
    
    # Spread formula
    spread = 2.0 * (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha))
    return spread.clip(lower=0.0)


def roll_spread(close: pd.Series, window: int = 20) -> pd.Series:
    """
    Roll (1984) effective bid-ask spread from return autocovariance.
    Spread = 2 * sqrt(max(0, -cov(dp_t, dp_{t-1})))
    """
    dp = close.diff()
    dp_lag = dp.shift(1)
    
    cov = (dp * dp_lag).rolling(window).mean() - (dp.rolling(window).mean() * dp_lag.rolling(window).mean())
    spread = 2.0 * np.sqrt(np.maximum(0.0, -cov))
    return spread


def vpin_toxicity(
    trade_df: pd.DataFrame,
    bucket_volume: float = 1000.0,
    n_buckets: int = 50
) -> pd.Series:
    """
    Volume-Synchronized Probability of Toxicity (VPIN).
    trade_df must contain: ['volume', 'side'] where side in (-1, 1).
    """
    df = trade_df.copy()
    df['signed_vol'] = df['volume'] * df['side']
    
    # Accumulate volume into constant buckets
    df['cum_vol'] = df['volume'].cumsum()
    df['bucket_id'] = (df['cum_vol'] // bucket_volume).astype(int)
    
    # Group by bucket
    bucket_agg = df.groupby('bucket_id').agg({
        'volume': 'sum',
        'signed_vol': 'sum'
    })
    
    # Buy volume = (vol + signed_vol)/2, Sell volume = (vol - signed_vol)/2
    # Imbalance = |Buy - Sell| = |signed_vol|
    bucket_agg['imbalance'] = bucket_agg['signed_vol'].abs()
    
    vpin = bucket_agg['imbalance'].rolling(n_buckets).mean() / bucket_volume
    return vpin

def kyle_lambda(
    price_diff: pd.Series,
    signed_volume: pd.Series,
    window: int = 50
) -> pd.Series:
    """
    Kyle's Lambda (Price Impact Coefficient).
    dp_t = lambda * (signed_vol_t) + eps
    """
    cov = (price_diff * signed_volume).rolling(window).mean() - (price_diff.rolling(window).mean() * signed_volume.rolling(window).mean())
    var_vol = signed_volume.rolling(window).var()
    lam = cov / var_vol.replace(0, np.nan)
    return lam.clip(lower=0.0)


def amihud_illiquidity(
    returns: pd.Series,
    dollar_volume: pd.Series,
    window: int = 20
) -> pd.Series:
    """
    Amihud (2002) Illiquidity Ratio: Mean of |r_t| / DollarVolume_t.
    """
    ratio = returns.abs() / dollar_volume.replace(0, np.nan)
    return ratio.rolling(window).mean()