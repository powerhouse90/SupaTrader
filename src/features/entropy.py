"""
Information-Theoretic Entropy Estimators (AFML Chapter 18)
"""

import numpy as np
import pandas as pd
from typing import Union


def shannon_entropy(series: Union[pd.Series, np.ndarray]) -> float:
    """
    Computes discrete Shannon Entropy H(X) in bits (Snippet 18.1).
    H(X) = -sum p_i * log2(p_i)
    """
    if isinstance(series, pd.Series):
        counts = series.value_counts(normalize=True).values
    else:
        _, counts = np.unique(series, return_counts=True)
        counts = counts / len(series)
        
    counts = counts[counts > 0]
    return float(-np.sum(counts * np.log2(counts)))


def lempel_ziv_entropy(msg: str) -> float:
    """
    Kontoyiannis / Lempel-Ziv Complexity Estimator of entropy (Snippet 18.4).
    Measures bitstream compressibility.
    """
    n = len(msg)
    if n <= 1:
        return 1.0
        
    lib = set()
    sub_str = ""
    for char in msg:
        sub_str += char
        if sub_str not in lib:
            lib.add(sub_str)
            sub_str = ""
            
    num_phrases = len(lib) + (1 if sub_str else 0)
    # Asymptotic entropy rate
    return float((num_phrases * np.log2(n)) / n)