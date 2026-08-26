"""
Optimal Execution with Alpha / Drift (Cartea et al. Ch 7)
"""

import numpy as np
from typing import Tuple


def execution_trajectory_with_alpha(
    total_shares_q: float,
    time_horizon_t: float,
    n_steps: int,
    alpha_0: float,
    decay_rho: float,
    phi_risk_aversion: float,
    eta_temp_impact: float
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes optimal inventory path q_t* taking into account a short-term directional alpha predictor.
    """
    times = np.linspace(0, time_horizon_t, n_steps + 1)
    kappa = np.sqrt(max(1e-4, phi_risk_aversion / eta_temp_impact))
    sinh_kt = np.sinh(kappa * time_horizon_t)
    
    # Baseline Almgren-Chriss
    q_base = total_shares_q * np.sinh(kappa * (time_horizon_t - times)) / max(1e-6, sinh_kt)
    
    # Alpha-induced tilt
    denom = max(1e-4, eta_temp_impact * (kappa ** 2 - decay_rho ** 2))
    factor = alpha_0 / denom
    
    term1 = (np.sinh(kappa * (time_horizon_t - times)) / max(1e-6, sinh_kt)) * (kappa * np.cosh(kappa * time_horizon_t) + decay_rho * np.sinh(kappa * time_horizon_t))
    term2 = kappa * np.cosh(kappa * (time_horizon_t - times)) + decay_rho * np.sinh(kappa * (time_horizon_t - times))
    
    q_tilt = factor * (term1 - term2)
    q_total = q_base + q_tilt
    return times, q_total