"""
Hyperparameter Tuning with Purged Cross-Validation (AFML Chapter 9)
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from sklearn.base import clone
from sklearn.metrics import log_loss, accuracy_score
from src.validation.cross_validation import PurgedKFold


class LogUniform:
    """
    Log-Uniform continuous random variable generator (Snippet 9.4).
    """
    def __init__(self, low: float = 1e-4, high: float = 1.0):
        self.low = np.log(low)
        self.high = np.log(high)

    def rvs(self, size: int = 1, random_state: Optional[int] = None) -> np.ndarray:
        if random_state is not None:
            np.random.seed(random_state)
        u = np.random.uniform(self.low, self.high, size=size)
        return np.exp(u)


def purged_random_search(
    estimator,
    param_distributions: Dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    cv: PurgedKFold,
    n_iter: int = 10,
    random_state: int = 42
) -> Dict[str, Any]:
    """
    Randomized hyperparameter search evaluating models exclusively via Purged & Embargoed CV.
    """
    np.random.seed(random_state)
    best_score = -np.inf
    best_params = None
    results = []

    for i in range(n_iter):
        sampled_params = {}
        for k, v in param_distributions.items():
            if hasattr(v, 'rvs'):
                sampled_params[k] = v.rvs(1)[0]
            elif isinstance(v, list):
                sampled_params[k] = np.random.choice(v)
            else:
                sampled_params[k] = v

        model = clone(estimator).set_params(**sampled_params)
        scores = []
        
        for train_idx, test_idx in cv.split(X, y):
            X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
            X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]
            
            model.fit(X_train, y_train)
            score = accuracy_score(y_test, model.predict(X_test))
            scores.append(score)
            
        mean_score = np.mean(scores)
        results.append({"params": sampled_params, "mean_score": mean_score})
        
        if mean_score > best_score:
            best_score = mean_score
            best_params = sampled_params

    return {
        "best_params": best_params,
        "best_score": best_score,
        "results": pd.DataFrame(results)
    }