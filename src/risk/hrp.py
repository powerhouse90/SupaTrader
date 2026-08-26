"""
Hierarchical Risk Parity (HRP) Portfolio Allocation (AFML Chapter 16)
"""

import pandas as pd
import numpy as np
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform
from typing import List


def get_quasi_diag(link: np.ndarray) -> List[int]:
    """
    Sorts clustered assets so that similar assets are placed next to each other (Snippet 16.2).
    """
    link = link.astype(int)
    sort_ix = pd.Series([link[-1, 0], link[-1, 1]])
    num_items = link[-1, 3]
    
    while sort_ix.max() >= num_items:
        sort_ix.index = range(0, sort_ix.shape[0] * 2, 2)
        df0 = sort_ix[sort_ix >= num_items]
        i = df0.index
        j = df0.values - num_items
        sort_ix[i] = link[j, 0]
        df0 = pd.Series(link[j, 1], index=i + 1)
        sort_ix = pd.concat([sort_ix, df0]).sort_index()
        sort_ix.index = range(sort_ix.shape[0])
        
    return sort_ix.tolist()


def get_cluster_var(cov: pd.DataFrame, cluster_items: List[str]) -> float:
    """
    Calculates cluster variance using inverse-variance intra-cluster weights.
    """
    cov_slice = cov.loc[cluster_items, cluster_items]
    w_diag = 1.0 / np.diag(cov_slice)
    w_diag /= w_diag.sum()
    return float(np.dot(w_diag.T, np.dot(cov_slice, w_diag)))


def get_rec_bisection(cov: pd.DataFrame, sort_ix: List[str]) -> pd.Series:
    """
    Recursively bisects the tree cluster to allocate risk parity weights top-down (Snippet 16.3).
    """
    w = pd.Series(1.0, index=sort_ix)
    clusters = [sort_ix]
    
    while len(clusters) > 0:
        clusters = [c[start:end] for c in clusters for start, end in ((0, len(c) // 2), (len(c) // 2, len(c))) if len(c) > 1]
        for i in range(0, len(clusters), 2):
            c1 = clusters[i]
            c2 = clusters[i + 1]
            var1 = get_cluster_var(cov, c1)
            var2 = get_cluster_var(cov, c2)
            alpha = 1.0 - var1 / (var1 + var2)
            w[c1] *= alpha
            w[c2] *= (1.0 - alpha)
            
    return w


def hrp_portfolio(returns: pd.DataFrame) -> pd.Series:
    """
    Computes Hierarchical Risk Parity portfolio weights (Snippet 16.4).
    """
    cov = returns.cov()
    corr = returns.corr()
    
    # 1. Tree clustering from correlation distance
    dist = np.sqrt(0.5 * (1.0 - corr.clip(-1.0, 1.0)))
    dist_condensed = squareform(dist.values, checks=False)
    link = linkage(dist_condensed, method='single')
    
    # 2. Quasi-diagonalization
    sort_ix_num = get_quasi_diag(link)
    sort_ix_labels = [returns.columns[i] for i in sort_ix_num]
    
    # 3. Recursive bisection
    weights = get_rec_bisection(cov, sort_ix_labels)
    return weights.reindex(returns.columns)