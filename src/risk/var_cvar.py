"""
Value at Risk (VaR) & Expected Shortfall (CVaR) (Tsay, Financial Time Series Ch 7)
"""

import numpy as np
import pandas as pd
from scipy.stats import norm, skew, kurtosis
from typing import Dict, Any


def compute_var_cvar(
    returns: pd.Series,
    confidence_level: float = 0.99,
    method: str = "cornish_fisher"
) -> Dict[str, float]:
    """
    Computes Value at Risk (VaR) and Expected Shortfall (CVaR / Conditional VaR).
    Methods: 'historical', 'parametric', 'cornish_fisher' (adjusts for skew/kurtosis).
    """
    r = returns.dropna().values
    alpha = 1.0 - confidence_level
    mean = np.mean(r)
    std = np.std(r)
    
    if method == "historical":
        var = -float(np.percentile(r, alpha * 100))
        tail = r[r <= -var]
        cvar = -float(np.mean(tail)) if len(tail) > 0 else var
    elif method == "parametric":
        z = norm.ppf(confidence_level)
        var = -(mean - z * std)
        phi_z = norm.pdf(z)
        cvar = -(mean - std * (phi_z / alpha))
    else:  # cornish_fisher
        z = norm.ppf(confidence_level)
        s = float(skew(r))
        k = float(kurtosis(r, fisher=True))  # Excess kurtosis
        
        # Cornish-Fisher expansion quantile
        z_cf = z + (z ** 2 - 1.0) * s / 6.0 + (z ** 3 - 3.0 * z) * k / 24.0 - (2.0 * z ** 3 - 5.0 * z) * (s ** 2) / 36.0
        var = -(mean - z_cf * std)
        tail = r[r <= -var]
        cvar = -float(np.mean(tail)) if len(tail) > 0 else var
        
    return {
        "confidence_level": confidence_level,
        "var": float(var),
        "cvar": float(cvar),
        "method": method
    }