"""
Purged & Embargoed Cross-Validation (AFML Chapter 7)
"""

import pandas as pd
import numpy as np
from itertools import combinations
from typing import Iterator, Tuple, List, Optional, Any
from sklearn.model_selection import KFold


def get_train_times(
    t1: pd.Series,
    test_times: pd.Series
) -> pd.Series:
    """
    Given test set events, purges training observations that overlap with test events (Snippet 7.1).
    """
    train = t1.copy(deep=True)
    for start_t, end_t in test_times.items():
        # 1. Train event ends during test interval
        df0 = train[(start_t <= train.index) & (train.index <= end_t)].index
        # 2. Train event starts during test interval
        df1 = train[(start_t <= train) & (train <= end_t)].index
        # 3. Train event wraps completely around test interval
        df2 = train[(train.index <= start_t) & (end_t <= train)].index
        
        purge_idx = df0.union(df1).union(df2)
        train = train.drop(purge_idx)
    return train


def get_embargo_times(
    times: pd.Series,
    pct_embargo: float = 0.01
) -> pd.Series:
    """
    Calculates embargo timestamp after test set ends (Snippet 7.2).
    """
    step = int(times.shape[0] * pct_embargo)
    if step == 0:
        return pd.Series(times.values, index=times.index)
        
    embargo = pd.Series(index=times.index, dtype='datetime64[ns]')
    for i, t in enumerate(times.index):
        if i + step < times.shape[0]:
            embargo.iloc[i] = times.index[i + step]
        else:
            embargo.iloc[i] = times.index[-1]
    return embargo


class PurgedKFold:
    """
    Scikit-learn compatible Purged & Embargoed K-Fold Cross Validator (Snippet 7.3).
    """
    def __init__(
        self,
        n_splits: int = 3,
        t1: Optional[pd.Series] = None,
        pct_embargo: float = 0.01
    ):
        self.n_splits = n_splits
        self.t1 = t1
        self.pct_embargo = pct_embargo

    def split(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        groups: Optional[Any] = None
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        if self.t1 is None:
            self.t1 = pd.Series(X.index, index=X.index)
            
        indices = np.arange(X.shape[0])
        embargo = int(X.shape[0] * self.pct_embargo)
        
        kf = KFold(n_splits=self.n_splits, shuffle=False)
        for train_idx, test_idx in kf.split(X):
            test_start = X.index[test_idx[0]]
            test_end = self.t1.loc[X.index[test_idx[-1]]]
            
            t1_train = self.t1.iloc[train_idx]
            purged_train = get_train_times(t1_train, pd.Series([test_end], index=[test_start]))
            
            if embargo > 0 and test_idx[-1] + 1 < X.shape[0]:
                embargo_end_idx = min(test_idx[-1] + 1 + embargo, X.shape[0])
                embargo_times = X.index[test_idx[-1] + 1 : embargo_end_idx]
                purged_train = purged_train.drop(embargo_times, errors='ignore')
                
            final_train_idx = np.where(X.index.isin(purged_train.index))[0]
            yield final_train_idx, test_idx

class CombinatorialPurgedKFold:
    """
    Combinatorial Purged Cross-Validation (CPCV) (AFML Chapter 12).
    Splits dataset into N groups, testing on all combinations of k test groups,
    producing (N choose k) backtest evaluation paths.
    """
    def __init__(
        self,
        n_splits: int = 5,
        n_test_splits: int = 2,
        t1: Optional[pd.Series] = None,
        pct_embargo: float = 0.01
    ):
        assert n_splits > n_test_splits, "n_splits must be greater than n_test_splits"
        self.n_splits = n_splits
        self.n_test_splits = n_test_splits
        self.t1 = t1
        self.pct_embargo = pct_embargo

    def split(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        groups: Optional[Any] = None
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        if self.t1 is None:
            self.t1 = pd.Series(X.index, index=X.index)
            
        n_samples = X.shape[0]
        group_size = n_samples // self.n_splits
        
        # Group indices
        group_indices = []
        for i in range(self.n_splits):
            start = i * group_size
            end = (i + 1) * group_size if i < self.n_splits - 1 else n_samples
            group_indices.append(np.arange(start, end))
            
        # Combinations of test groups
        for test_groups in combinations(range(self.n_splits), self.n_test_splits):
            test_idx = np.concatenate([group_indices[g] for g in test_groups])
            test_idx.sort()
            
            train_groups = [g for g in range(self.n_splits) if g not in test_groups]
            raw_train_idx = np.concatenate([group_indices[g] for g in train_groups])
            
            # Purge and embargo
            test_times = pd.Series(
                self.t1.loc[X.index[test_idx]].values,
                index=X.index[test_idx]
            )
            t1_train = self.t1.iloc[raw_train_idx]
            purged_train = get_train_times(t1_train, test_times)
            
            final_train_idx = np.where(X.index.isin(purged_train.index))[0]
            yield final_train_idx, test_idx