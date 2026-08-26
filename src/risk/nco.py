"""
Nested Clustered Optimization (NCO) (ML for Asset Managers, Ch 7)
"""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from src.risk.denoise import denoise_covariance
from typing import Optional


def nco_portfolio(
    returns: pd.DataFrame,
    n_clusters: Optional[int] = None,
    denoise: bool = True
) -> pd.Series:
    """
    Computes Nested Clustered Optimization (NCO) portfolio weights.
    Partitions assets into clusters, optimizes intra-cluster, and optimizes inter-cluster.
    """
    t, n = returns.shape
    q = max(1.0, t / n)
    cov = returns.cov()
    
    if denoise:
        cov_clean = denoise_covariance(cov, q=q)
    else:
        cov_clean = cov
        
    corr = cov_clean.values / np.outer(np.sqrt(np.diag(cov_clean)), np.sqrt(np.diag(cov_clean)))
    
    # 1. Cluster assets
    dist = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, 1.0))
    dist_condensed = squareform(dist, checks=False)
    link = linkage(dist_condensed, method='ward')
    
    if n_clusters is None:
        n_clusters = max(2, min(n // 2, 5))
    clusters = fcluster(link, t=n_clusters, criterion='maxclust')
    
    # 2. Intra-cluster weights
    w_intra = np.zeros(n)
    cluster_weights = []
    
    for k in range(1, n_clusters + 1):
        idx = np.where(clusters == k)[0]
        if len(idx) == 0:
            continue
        cov_k = cov_clean.iloc[idx, idx].values
        inv_diag = 1.0 / np.diag(cov_k)
        w_k = inv_diag / inv_diag.sum()
        w_intra[idx] = w_k
        cluster_weights.append((k, idx, w_k))
        
    # 3. Inter-cluster covariance
    k_cov = np.zeros((len(cluster_weights), len(cluster_weights)))
    for i, (_, idx_i, w_i) in enumerate(cluster_weights):
        for j, (_, idx_j, w_j) in enumerate(cluster_weights):
            cov_slice = cov_clean.iloc[idx_i, idx_j].values
            k_cov[i, j] = np.dot(w_i.T, np.dot(cov_slice, w_j))
            
    # Inter-cluster allocation
    inv_diag_k = 1.0 / np.diag(k_cov)
    w_inter = inv_diag_k / inv_diag_k.sum()
    
    # 4. Final combined asset weights
    final_w = np.zeros(n)
    for i, (_, idx_i, w_i) in enumerate(cluster_weights):
        final_w[idx_i] = w_i * w_inter[i]
        
    return pd.Series(final_w, index=returns.columns)