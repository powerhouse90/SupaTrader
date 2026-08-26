"""
SupaTrader Production Model Training & Purged Cross-Validation Pipeline
Executes Book 1-10 quantitative workflow:
FFD Features -> Triple Barrier -> Meta-Labeling -> Purged CV -> Platt Calibration -> Export
"""

import sys
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from src.collectors.historical import HistoricalBootstrapper
from src.features.stationarity import frac_diff_ffd
from src.features.microstructure import corwin_schultz_spread, amihud_illiquidity
from src.features.seasonality import compute_diurnal_volume_profile, deseasonalize_volume
from src.labeling.volatility import get_daily_vol
from src.labeling.triple_barrier import add_vertical_barrier, get_events
from src.labeling.meta_labeling import get_bins
from src.labeling.trend_scanning import trend_scanning_labels
from src.models.pipeline import DualLayerModelPipeline
from src.validation.cross_validation import PurgedKFold
from src.validation.feature_importance import get_mda_importance
from src.validation.backtest_stats import get_psr, get_dsr


def train_production_pipeline(symbol: str = "BTC"):
    print("=" * 70)
    print(f"ÃƒÂ°Ã…Â¸Ã…Â¡Ã¢â€šÂ¬ TRAINING SUPATRADER PRODUCTION MODEL PIPELINE: {symbol}")
    print("=" * 70)

    # 1. Load historical dataset
    boot = HistoricalBootstrapper()
    print(f"1. Fetching 30-day historical dataset for {symbol}...")
    df = boot.fetch_hyperliquid_candles(symbol, interval="1h", lookback_days=30)
    assert len(df) > 100, f"Insufficient historical data for {symbol}"
    print(f"   Dataset loaded: {len(df)} 1h bars from {df.index.min()} to {df.index.max()}")

    # 2. Feature Engineering (Fractional Differentiation + Microstructure)
    print("2. Generating Fractional Differentiation (FFD) & Microstructure Features...")
    close_log = np.log(df["close"])
    df_ffd = frac_diff_ffd(close_log, d=0.40, threshold=1e-4)
    df["feat_ffd"] = df_ffd.bfill().ffill()

    # High-Low Corwin Schultz Spread
    df["feat_cs_spread"] = corwin_schultz_spread(df["high"], df["low"]).fillna(0.0)
    # Amihud Illiquidity
    returns = df["close"].pct_change().fillna(0.0)
    df["feat_amihud"] = amihud_illiquidity(returns, df["dollar_volume"], window=12).fillna(0.0)
    
    # Deseasonalized Volume
    diurnal_phi = compute_diurnal_volume_profile(df, timestamp_col="timestamp_open", volume_col="volume")
    df["feat_norm_vol"] = deseasonalize_volume(df["volume"], diurnal_phi).fillna(1.0)
    
    # Rolling Returns Momentum
    df["feat_ret_3"] = df["close"].pct_change(3).fillna(0.0)
    df["feat_ret_12"] = df["close"].pct_change(12).fillna(0.0)

    feature_cols = ["feat_ffd", "feat_cs_spread", "feat_amihud", "feat_norm_vol", "feat_ret_3", "feat_ret_12"]
    X = df[feature_cols].dropna()

    # 3. Labeling: Trend Scanning (Primary Direction) & Triple-Barrier (Meta Target)
    print("3. Generating Trend-Scanning Primary Signals & Triple-Barrier Meta-Labels...")
    trend_df = trend_scanning_labels(df["close"], horizons=[3, 6, 12], min_t_stat=1.2)
    
    # Dynamic Volatility for Triple Barrier
    vol = get_daily_vol(df["close"], span=24)
    t1_vertical = add_vertical_barrier(t_events=df.index, close=df["close"], num_days=1.0)
    
    # Align events with trend directions
    common_ev_idx = df.index.intersection(trend_df.index)
    primary_side = trend_df.loc[common_ev_idx, "label"].replace(0, 1)
    
    events = get_events(
        close=df["close"],
        t_events=common_ev_idx,
        pt_sl=(2.0, 1.0),
        target=vol,
        min_ret=0.001,
        vertical_barrier=t1_vertical,
        side=primary_side
    )
    
    meta_bins = get_bins(events, df["close"])
    
    common_idx = X.index.intersection(meta_bins.index).intersection(primary_side.index)
    X_aligned = X.loc[common_idx]
    y_primary = primary_side.loc[common_idx]
    y_meta = meta_bins.loc[common_idx, "bin"].astype(int)

    print(f"   Aligned Samples: {len(X_aligned)} | Positive Meta-Labels (Profitable Trades): {y_meta.mean()*100:.1f}%")

    # 4. Purged Cross-Validation & Feature Importance (AFML Ch 7 & 8)
    print("4. Evaluating Features via Purged K-Fold MDA...")
    cv = PurgedKFold(n_splits=3, t1=events.loc[common_idx, "t1"], pct_embargo=0.01)
    base_clf = RandomForestClassifier(n_estimators=40, max_depth=3, random_state=42)
    mda_scores = get_mda_importance(base_clf, X_aligned, y_meta, cv=cv)
    print("   Top Features by Purged MDA Importance:")
    for feat, row in mda_scores.head(4).iterrows():
        print(f"    - {feat}: Mean Importance = {row['mean_importance']:.4f}")

    # 5. Model Fitting & Dual-Layer Pipeline Calibration
    print("5. Fitting Dual-Layer Pipeline & Calibrating Probability Output...")
    pipeline = DualLayerModelPipeline(
        primary_model=GradientBoostingClassifier(n_estimators=50, max_depth=3, random_state=42),
        meta_model=RandomForestClassifier(n_estimators=50, max_depth=3, random_state=42),
        min_win_prob_threshold=0.52
    )
    pipeline.fit(X_aligned, y_primary, y_meta)

    # 6. Backtest Statistics & Deflated Sharpe Ratio (DSR)
    print("6. Computing Backtest Statistics & Deflated Sharpe Ratio...")
    preds = pipeline.meta_model.predict_proba(X_aligned)[:, 1]
    strategy_returns = returns.loc[common_idx] * np.where(preds >= 0.52, y_primary, 0)
    
    mean_sr = float(strategy_returns.mean() / max(1e-4, strategy_returns.std()) * np.sqrt(24 * 365))
    psr = get_psr(strategy_returns, benchmark_sr=0.0)
    dsr = get_dsr(strategy_returns, num_trials=5, var_sr_trials=0.05)
    
    print(f"   Annualized Sharpe Ratio: {mean_sr:.2f}")
    print(f"   Probabilistic Sharpe Ratio (PSR): {psr*100:.1f}%")
    print(f"   Deflated Sharpe Ratio (DSR):      {dsr*100:.1f}%")

    # 7. Serializing Production Model
    out_file = Path("models/production_models.pkl")
    with open(out_file, "wb") as f:
        pickle.dump({
            "symbol": symbol,
            "pipeline": pipeline,
            "feature_cols": feature_cols,
            "annualized_sr": mean_sr,
            "psr": psr,
            "dsr": dsr
        }, f)

    print("=" * 70)
    print(f"ÃƒÂ¢Ã…â€œÃ¢â‚¬Â¦ PRODUCTION MODEL SAVED: {out_file.resolve()}")
    print("=" * 70)
    return out_file


if __name__ == "__main__":
    train_production_pipeline(symbol="BTC")