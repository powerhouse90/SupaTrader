"""
Sequential Bootstrapping Algorithm (AFML Snippets 4.3 - 4.5)
"""

import pandas as pd
import numpy as np


def get_indicator_matrix(
    bar_index: pd.DatetimeIndex,
    t1: pd.Series
) -> pd.DataFrame:
    """
    Constructs an indicator matrix of shape (num_bars, num_events) where M[t, i] = 1 if event i is active at bar t.
    """
    t1_clean = t1.dropna()
    ind_m = pd.DataFrame(0, index=bar_index, columns=range(len(t1_clean)), dtype=np.int8)
    for i, (t0, end_t) in enumerate(t1_clean.items()):
        ind_m.loc[t0:end_t, i] = 1
    return ind_m


def get_avg_uniqueness(ind_matrix: pd.DataFrame) -> float:
    """
    Computes average uniqueness of an indicator matrix subset (Snippet 4.4).
    Uses vectorized numpy computation to avoid DataFrame column collision on repeated bootstrap samples.
    """
    mat = ind_matrix.values.astype(float)
    concurrency = mat.sum(axis=1, keepdims=True)
    
    with np.errstate(divide='ignore', invalid='ignore'):
        uniqueness = np.where(concurrency > 0, mat / concurrency, 0.0)
        
    active_u = uniqueness[uniqueness > 0]
    return float(np.mean(active_u)) if len(active_u) > 0 else 1.0


def seq_bootstrap(
    ind_matrix: pd.DataFrame,
    sample_length: int = None,
    random_state: int = 42
) -> list:
    """
    Draws a sample set sequentially with probability proportional to marginal uniqueness (Snippet 4.5).
    """
    np.random.seed(random_state)
    n_cols = ind_matrix.shape[1]
    if sample_length is None:
        sample_length = n_cols
        
    phi = []
    while len(phi) < sample_length:
        avg_u = []
        for i in range(n_cols):
            candidate_cols = phi + [i]
            sub_m = ind_matrix.iloc[:, candidate_cols]
            u = get_avg_uniqueness(sub_m)
            avg_u.append(u)
            
        prob = np.array(avg_u)
        prob_sum = prob.sum()
        if prob_sum > 0:
            prob = prob / prob_sum
        else:
            prob = np.ones(n_cols) / n_cols
            
        chosen = np.random.choice(range(n_cols), p=prob)
        phi.append(chosen)
        
    return phi