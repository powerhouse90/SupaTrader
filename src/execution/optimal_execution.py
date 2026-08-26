"""
Almgren-Chriss Optimal Liquidation Trajectory (Cartea et al. Ch 6)
"""

import numpy as np
from typing import Tuple


def almgren_chriss_trajectory(
    total_shares_q: float,
    time_horizon_t: float,
    n_steps: int,
    phi_risk_aversion: float,
    eta_temp_impact: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes optimal inventory path q_t* and trading rate nu_t* over horizon T.
    q_t* = Q * sinh(kappa * (T - t)) / sinh(kappa * T)
    nu_t* = kappa * Q * cosh(kappa * (T - t)) / sinh(kappa * T)
    where kappa = sqrt(phi / eta)
    """
    assert time_horizon_t > 0, "Horizon T must be positive"
    assert eta_temp_impact > 0, "Temporary impact eta must be positive"
    assert phi_risk_aversion >= 0, "Risk aversion phi must be non-negative"
    
    times = np.linspace(0, time_horizon_t, n_steps + 1)
    
    if phi_risk_aversion == 0:
        # Linear TWAP execution
        q_t = total_shares_q * (1.0 - times / time_horizon_t)
        nu_t = np.full(len(times), total_shares_q / time_horizon_t)
    else:
        kappa = np.sqrt(phi_risk_aversion / eta_temp_impact)
        sinh_kT = np.sinh(kappa * time_horizon_t)
        
        q_t = total_shares_q * np.sinh(kappa * (time_horizon_t - times)) / sinh_kT
        nu_t = kappa * total_shares_q * np.cosh(kappa * (time_horizon_t - times)) / sinh_kT
        
    return times, q_t, nu_t