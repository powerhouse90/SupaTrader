"""
Dual-Layer Supervised Meta-Model Pipeline (AFML Chapter 3, 4, 10)
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, Optional
from sklearn.ensemble import RandomForestClassifier
from src.risk.sizing import get_bet_size


class DualLayerModelPipeline:
    """
    Dual-Layer Predictive Architecture:
    1. Primary Model: Predicts market direction side in {-1, 1}.
    2. Meta-Model: Predicts whether the primary model's trade will hit profit barrier (P(Win) in [0, 1]).
    3. Bet Sizer: Maps meta-model probability into continuous Kelly bet size in [-1, 1].
    """
    def __init__(
        self,
        primary_model: Optional[Any] = None,
        meta_model: Optional[Any] = None,
        min_win_prob_threshold: float = 0.55
    ):
        self.primary_model = primary_model if primary_model is not None else RandomForestClassifier(n_estimators=50, max_depth=4, random_state=42)
        self.meta_model = meta_model if meta_model is not None else RandomForestClassifier(n_estimators=50, max_depth=3, random_state=42)
        self.min_win_prob_threshold = min_win_prob_threshold
        self.is_fitted = False

    def fit(
        self,
        X: pd.DataFrame,
        y_primary: pd.Series,
        y_meta: pd.Series,
        sample_weights: Optional[pd.Series] = None
    ):
        """Fits both primary and meta models on feature matrix X."""
        # 1. Fit Primary Model
        self.primary_model.fit(X, y_primary, sample_weight=sample_weights)
        
        # 2. Fit Meta Model
        self.meta_model.fit(X, y_meta, sample_weight=sample_weights)
        self.is_fitted = True

    def predict_trade(self, feature_vector: pd.DataFrame) -> Dict[str, Any]:
        """
        Processes real-time feature vector and outputs trade decision:
        - raw_side: -1 or 1
        - meta_prob: Win probability [0, 1]
        - execute_trade: True if meta_prob >= threshold
        - bet_size: Signed continuous size in [-1, 1]
        """
        assert self.is_fitted, "Pipeline must be fitted before prediction"
        
        # 1. Primary Direction
        raw_side = int(self.primary_model.predict(feature_vector)[0])
        
        # 2. Meta-Model Confidence
        probs = self.meta_model.predict_proba(feature_vector)[0]
        meta_prob = float(probs[1]) if len(probs) > 1 else float(probs[0])
        
        # 3. Decision & Sizing
        execute = meta_prob >= self.min_win_prob_threshold
        
        # Continuous sigmoid bet size
        raw_size = float(get_bet_size(meta_prob, step_size=0.0))
        final_bet_size = float(raw_side * raw_size) if execute else 0.0
        
        return {
            "side": raw_side if execute else 0,
            "meta_prob": meta_prob,
            "execute_trade": execute,
            "bet_size": final_bet_size
        }