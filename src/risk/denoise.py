"""
Marcenko-Pastur Covariance Denoising & Detoning (ML for Asset Managers, Ch 2)
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from typing import Tuple, Optional


def marcenko_pastur_pdf(var: float, q: float, pts: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes theoretical Marcenko-Pastur probability density function.
    lambda_pm = var * (1 pm sqrt(1/q))^2
    """
    assert q >= 1.0, "q = T / N must be >= 1"
    e_min = var * (1.0 - np.sqrt(1.0 / q)) ** 2
    e_max = var * (1.0 + np.sqrt(1.0 / q)) ** 2
    e_vals = np.linspace(e_min, e_max, pts)
    
    pdf = q / (2.0 * np.pi * var * e_vals) * np.sqrt((e_max - e_vals) * (e_vals - e_min))
    return e_vals, pdf


def denoise_covariance(
    cov: pd.DataFrame,
    q: float,
    b_width: float = 0.01,
    detone: bool = False,
    market_components: int = 1
) -> pd.DataFrame:
    """
    Denoises empirical covariance matrix via Marcenko-Pastur eigenvalue thresholding (Snippet 2.3 & 2.4).
    Optionally detones by stripping dominant market eigenvectors.
    """
    # 1. Convert cov to correlation matrix
    std = np.sqrt(np.diag(cov))
    corr = cov.values / np.outer(std, std)
    
    # 2. Spectral decomposition
    evals, evecs = np.linalg.eigh(corr)
    indices = evals.argsort()[::-1]
    evals, evecs = evals[indices], evecs[:, indices]
    
    n = cov.shape[0]
    # Maximum theoretical noise eigenvalue
    var_noise = 1.0  # Normalized correlation variance
    lambda_plus = var_noise * (1.0 + np.sqrt(1.0 / q)) ** 2
    
    # 3. Identify signal components
    n_signals = max(1, np.sum(evals > lambda_plus))
    
    # 4. Constant residual eigenvalue replacement for noise
    evals_denoised = evals.copy()
    evals_denoised[n_signals:] = evals[n_signals:].mean()
    
    # 5. Optional detoning
    if detone:
        evals_denoised[:market_components] = 0.0
        
    # 6. Reconstruct correlation
    corr_denoised = np.dot(evecs, np.dot(np.diag(evals_denoised), evecs.T))
    
    # Rescale diagonal to 1.0
    diag_inv = 1.0 / np.sqrt(np.diag(corr_denoised))
    corr_denoised = corr_denoised * np.outer(diag_inv, diag_inv)
    
    # 7. Reconstruct covariance
    cov_denoised = corr_denoised * np.outer(std, std)
    return pd.DataFrame(cov_denoised, index=cov.index, columns=cov.columns)