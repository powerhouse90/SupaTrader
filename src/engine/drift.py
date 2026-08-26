"""
Statistical Feature Drift Detector (AFML Ch 17 & Tsay)
"""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from typing import Dict, Any


class FeatureDriftDetector:
    """
    Monitors incoming streaming features against training reference distributions using Kolmogorov-Smirnov test.
    """
    def __init__(self, p_val_threshold: float = 0.01):
        self.p_val_threshold = p_val_threshold
        self.reference_distributions: Dict[str, np.ndarray] = {}

    def set_reference(self, feature_name: str, baseline_values: np.ndarray):
        """Sets reference baseline distribution from training set."""
        self.reference_distributions[feature_name] = np.array(baseline_values)

    def test_drift(self, feature_name: str, live_window_values: np.ndarray) -> Dict[str, Any]:
        """
        Runs KS 2-sample test comparing live streaming window against baseline.
        """
        if feature_name not in self.reference_distributions:
            return {"drift_detected": False, "p_value": 1.0, "reason": "No reference distribution"}

        ref = self.reference_distributions[feature_name]
        live = np.array(live_window_values)
        
        stat, p_val = ks_2samp(ref, live)
        drift_detected = bool(p_val < self.p_val_threshold)
        
        return {
            "feature": feature_name,
            "ks_statistic": float(stat),
            "p_value": float(p_val),
            "drift_detected": drift_detected,
            "action": "TRIGGER_RETRAINING" if drift_detected else "NO_ACTION"
        }