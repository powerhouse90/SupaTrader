"""
Online Kalman Filter Dynamic Linear Regression (Chan, Algorithmic Trading Ch 3)
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any, Optional


class KalmanHedgeRatio:
    """
    Online 2-State Kalman Filter tracking dynamic hedge ratio beta_t and intercept alpha_t.
    y_t = beta_t * x_t + alpha_t + e_t
    """
    def __init__(
        self,
        delta: float = 1e-4,
        ve: float = 1e-3,
        vt: Optional[float] = None
    ):
        self.delta = delta
        self.ve = vt if vt is not None else ve
        
        # State vector: [alpha, beta]^T
        self.theta = np.zeros(2, dtype=float)
        
        # Covariance matrix R_t
        self.R = np.zeros((2, 2), dtype=float)
        
        # State noise covariance W_t = delta / (1 - delta) * I
        self.W = (delta / (1.0 - delta)) * np.eye(2)
        
        self.is_initialized = False

    def update(self, y: float, x: float) -> Tuple[float, float, float, float]:
        """
        Updates Kalman filter state given new observation (y_t, x_t).
        Returns (alpha_t, beta_t, prediction_error e_t, error_variance Q_t).
        """
        F = np.array([1.0, x], dtype=float)
        
        if not self.is_initialized:
            self.theta = np.array([0.0, y / x if x != 0 else 1.0])
            self.R = np.eye(2)
            self.is_initialized = True
            
        R_prior = self.R + self.W
        Q = float(F @ R_prior @ F.T + self.ve)
        y_hat = float(F @ self.theta)
        error = float(y - y_hat)
        
        K = (R_prior @ F.T) / Q
        self.theta = self.theta + K * error
        self.R = R_prior - np.outer(K, F @ R_prior)
        
        alpha_t = float(self.theta[0])
        beta_t = float(self.theta[1])
        
        return alpha_t, beta_t, error, Q

    def batch_process(self, y_series: pd.Series, x_series: pd.Series) -> pd.DataFrame:
        """Processes historical series batch through Kalman filter."""
        alphas, betas, errors, variances = [], [], [], []
        
        for y, x in zip(y_series, x_series):
            a, b, e, q = self.update(float(y), float(x))
            alphas.append(a)
            betas.append(b)
            errors.append(e)
            variances.append(q)
            
        return pd.DataFrame({
            "alpha": alphas,
            "beta": betas,
            "error": errors,
            "variance": variances,
            "z_score": [e / np.sqrt(max(1e-6, q)) for e, q in zip(errors, variances)]
        }, index=y_series.index)


OnlineKalmanFilter = KalmanHedgeRatio