"""
Synthetic Price Path Generators (AFML Chapter 13)
"""

import numpy as np
import pandas as pd
from typing import Tuple


def generate_ou_path(
    s0: float,
    theta: float,
    mu: float,
    sigma: float,
    n_steps: int,
    dt: float = 1.0,
    random_state: int = 42
) -> pd.Series:
    """
    Generates exact discrete Ornstein-Uhlenbeck (OU) mean-reverting price path.
    """
    np.random.seed(random_state)
    s = np.zeros(n_steps)
    s[0] = s0
    
    exp_theta = np.exp(-theta * dt)
    var_scale = np.sqrt((sigma ** 2) / (2.0 * theta) * (1.0 - np.exp(-2.0 * theta * dt)))
    
    for t in range(1, n_steps):
        z = np.random.normal(0, 1)
        s[t] = s[t - 1] * exp_theta + mu * (1.0 - exp_theta) + var_scale * z
        
    return pd.Series(s, name="OU_Price")


def generate_heston_path(
    s0: float,
    v0: float,
    kappa: float,
    v_bar: float,
    xi: float,
    rho: float,
    n_steps: int,
    dt: float = 1.0 / 252.0,
    random_state: int = 42
) -> Tuple[pd.Series, pd.Series]:
    """
    Generates synthetic Heston stochastic volatility path with correlation rho.
    """
    np.random.seed(random_state)
    s = np.zeros(n_steps)
    v = np.zeros(n_steps)
    s[0] = s0
    v[0] = v0
    
    for t in range(1, n_steps):
        z1 = np.random.normal(0, 1)
        z2 = rho * z1 + np.sqrt(1.0 - rho ** 2) * np.random.normal(0, 1)
        
        # Volatility update with truncation at zero
        v_prev = max(0.0, v[t - 1])
        v[t] = v_prev + kappa * (v_bar - v_prev) * dt + xi * np.sqrt(v_prev * dt) * z2
        v[t] = max(1e-6, v[t])
        
        # Price update
        s[t] = s[t - 1] * np.exp(-0.5 * v_prev * dt + np.sqrt(v_prev * dt) * z1)
        
    return pd.Series(s, name="Heston_Price"), pd.Series(v, name="Heston_Variance")