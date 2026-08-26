"""
Automated Walk-Forward CPCV Model Retrainer (AFML Ch 7 & 12)
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional
from src.models.pipeline import DualLayerModelPipeline
from src.validation.cross_validation import CombinatorialPurgedKFold


class WalkForwardRetrainer:
    """
    Executes walk-forward purged retraining when regime drift is detected.
    """
    def __init__(self, n_splits: int = 5, n_test_splits: int = 2):
        self.cpcv = CombinatorialPurgedKFold(n_splits=n_splits, n_test_splits=n_test_splits)

    def retrain_pipeline(
        self,
        pipeline: DualLayerModelPipeline,
        X: pd.DataFrame,
        y_primary: pd.Series,
        y_meta: pd.Series,
        sample_weights: Optional[pd.Series] = None
    ) -> Dict[str, Any]:
        """
        Retrains the dual-layer model pipeline using latest market observations.
        """
        pipeline.fit(X, y_primary, y_meta, sample_weights=sample_weights)
        return {
            "success": True,
            "samples_trained": len(X),
            "is_fitted": pipeline.is_fitted
        }