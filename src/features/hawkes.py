"""
Hawkes Point Process Intensity & Branching Ratio (Trades, Quotes & Prices, Ch 9)
"""

import numpy as np
import pandas as pd
from typing import Tuple


def compute_hawkes_intensity(
    timestamps_sec: np.ndarray,
    mu: float,
    alpha: float,
    beta: float
) -> Tuple[np.ndarray, float]:
    """
    Computes recursive univariate Hawkes process intensity lambda(t) and branching ratio eta.
    lambda(t_k) = mu + (lambda(t_{k-1}) - mu) * exp(-beta * (t_k - t_{k-1})) + alpha
    Branching Ratio eta = alpha / beta
    """
    assert beta > 0, "Beta decay must be positive"
    n = len(timestamps_sec)
    if n == 0:
        return np.array([]), alpha / beta
        
    lam = np.zeros(n, dtype=float)
    lam[0] = mu + alpha
    
    for i in range(1, n):
        dt = max(0.0, timestamps_sec[i] - timestamps_sec[i - 1])
        lam[i] = mu + (lam[i - 1] - mu) * np.exp(-beta * dt) + alpha
        
    branching_ratio = alpha / beta
    return lam, branching_ratio

class StreamingHawkesProcess:
    """
    Streaming recursive Hawkes point process for real-time cascade detection.
    """
    def __init__(self, mu: float = 0.1, alpha: float = 0.5, beta: float = 1.0):
        self.mu = mu
        self.alpha = alpha
        self.beta = beta
        self.branching_ratio = alpha / beta
        self.last_ts: Optional[float] = None
        self.current_intensity: float = mu

    def add_event(self, timestamp_sec: float) -> float:
        if self.last_ts is None:
            self.current_intensity = self.mu + self.alpha
        else:
            dt = max(0.0, timestamp_sec - self.last_ts)
            self.current_intensity = self.mu + (self.current_intensity - self.mu) * np.exp(-self.beta * dt) + self.alpha
        self.last_ts = timestamp_sec
        return self.current_intensity

    def get_intensity_and_branching(self, current_ts_sec: float) -> Tuple[float, float]:
        if self.last_ts is None:
            return self.mu, self.branching_ratio
        dt = max(0.0, current_ts_sec - self.last_ts)
        decayed_intensity = self.mu + (self.current_intensity - self.mu) * np.exp(-self.beta * dt)
        return float(decayed_intensity), float(self.branching_ratio)