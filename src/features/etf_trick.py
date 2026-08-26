"""
Multi-Product Series & Spread Construction (Advances in Financial Machine Learning, Section 2.4)

Implements:
- PCA risk allocation weights (Snippet 2.1)
- Continuous synthetic asset / spread tracking via the ETF Trick
"""

from typing import Optional
import numpy as np
import pandas as pd


def pca_weights(
    cov: np.ndarray,
    risk_dist: Optional[np.ndarray] = None,
    risk_target: float = 1.0
) -> np.ndarray:
    """
    Computes PCA portfolio weights matching a target risk allocation distribution (Snippet 2.1).
    
    Parameters:
    - cov: Covariance matrix (must be symmetric/Hermitian)
    - risk_dist: Distribution of risk per principal component. Defaults to lowest eigenvalue.
    - risk_target: Overall portfolio volatility target.
    
    Returns:
    - wghts: Array of portfolio allocation weights.
    """
    evals, evecs = np.linalg.eigh(cov)
    indices = evals.argsort()[::-1]  # Sort descending
    evals, evecs = evals[indices], evecs[:, indices]
    
    if risk_dist is None:
        risk_dist = np.zeros(cov.shape[0])
        risk_dist[-1] = 1.0  # Allocate to smallest eigenvalue (mean-reversion)
        
    loads = risk_target * np.sqrt(risk_dist / evals)
    wghts = np.dot(evecs, loads.reshape(-1, 1)).flatten()
    return wghts


def etf_trick(
    prices: pd.DataFrame,
    weights: pd.DataFrame,
    funding_rates: Optional[pd.DataFrame] = None,
    costs: Optional[pd.DataFrame] = None
) -> pd.Series:
    """
    Constructs a continuous synthetic asset (ETF Trick) from a multi-asset portfolio with
    rebalancing weights, funding/carry payments, and transaction frictions.
    
    Parameters:
    - prices: DataFrame of asset prices indexed by timestamp.
    - weights: DataFrame of asset allocation weights.
    - funding_rates: DataFrame of funding/dividends d_{i, t}.
    - costs: DataFrame of transaction/rebalancing costs c_{i, t}.
    
    Returns:
    - pd.Series: Total return index series K_t.
    """
    p_diff = prices.diff()
    p_prev = prices.shift(1)
    
    if funding_rates is None:
        funding_rates = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    if costs is None:
        costs = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
        
    # Asset unit returns including carry and friction
    asset_ret = (p_diff + funding_rates - costs) / p_prev
    w_lag = weights.shift(1).fillna(0.0)
    
    # Portfolio periodic return
    port_ret = (w_lag * asset_ret).sum(axis=1)
    
    # Cumulative index
    k_t = (1.0 + port_ret).cumprod()
    k_t.iloc[0] = 1.0
    return k_t
