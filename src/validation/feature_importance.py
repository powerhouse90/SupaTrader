"""
Feature Importance with Purged Cross-Validation (AFML Chapter 8)
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional
from sklearn.metrics import log_loss, accuracy_score
from src.validation.cross_validation import PurgedKFold


def get_mda_importance(
    clf,
    X: pd.DataFrame,
    y: pd.Series,
    cv: PurgedKFold,
    scoring: str = "neg_log_loss",
    random_state: int = 42
) -> pd.DataFrame:
    """
    Mean Decrease Accuracy (MDA) permutation importance with Purged K-Fold CV (Snippet 8.3).
    """
    np.random.seed(random_state)
    scores = pd.DataFrame(columns=X.columns)
    base_scores = []
    
    for train_idx, test_idx in cv.split(X, y):
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]
        
        clf.fit(X_train, y_train)
        
        if scoring == "neg_log_loss":
            probs = clf.predict_proba(X_test)
            base_score = -log_loss(y_test, probs, labels=clf.classes_)
        else:
            preds = clf.predict(X_test)
            base_score = accuracy_score(y_test, preds)
            
        base_scores.append(base_score)
        
        fold_scores = {}
        for col in X.columns:
            X_test_perm = X_test.copy()
            X_test_perm[col] = np.random.permutation(X_test_perm[col].values)
            
            if scoring == "neg_log_loss":
                probs_perm = clf.predict_proba(X_test_perm)
                perm_score = -log_loss(y_test, probs_perm, labels=clf.classes_)
            else:
                preds_perm = clf.predict(X_test_perm)
                perm_score = accuracy_score(y_test, preds_perm)
                
            # Importance = Baseline Score - Permuted Score
            fold_scores[col] = base_score - perm_score
            
        scores = pd.concat([scores, pd.DataFrame([fold_scores])], ignore_index=True)
        
    mean_imp = scores.mean(axis=0)
    std_imp = scores.std(axis=0) / np.sqrt(cv.n_splits)
    
    out = pd.DataFrame({
        "mean_importance": mean_imp,
        "std_err": std_imp
    })
    out["z_score"] = out["mean_importance"] / out["std_err"].replace(0, np.nan)
    return out.sort_values(by="mean_importance", ascending=False)

def get_sfi_importance(
    clf_base,
    X: pd.DataFrame,
    y: pd.Series,
    cv: PurgedKFold,
    scoring: str = "accuracy"
) -> pd.DataFrame:
    """
    Single Feature Importance (SFI) (AFML Snippet 8.4).
    Evaluates out-of-sample performance of each individual feature in isolation,
    completely immune to multicollinearity and substitution effects.
    """
    from sklearn.base import clone
    records = []
    
    for col in X.columns:
        X_col = X[[col]]
        fold_scores = []
        
        for train_idx, test_idx in cv.split(X_col, y):
            X_train, y_train = X_col.iloc[train_idx], y.iloc[train_idx]
            X_test, y_test = X_col.iloc[test_idx], y.iloc[test_idx]
            
            model = clone(clf_base)
            model.fit(X_train, y_train)
            
            if scoring == "accuracy":
                score = accuracy_score(y_test, model.predict(X_test))
            else:
                probs = model.predict_proba(X_test)
                score = -log_loss(y_test, probs, labels=model.classes_)
                
            fold_scores.append(score)
            
        records.append({
            "feature": col,
            "mean_score": np.mean(fold_scores),
            "std_score": np.std(fold_scores) / np.sqrt(cv.n_splits)
        })
        
    df_res = pd.DataFrame(records).set_index("feature")
    return df_res.sort_values(by="mean_score", ascending=False)