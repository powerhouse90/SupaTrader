# Quantitative Trading Harness: 10-Book Curriculum & Architecture Matrix

This document tracks the complete mathematical extraction, formal specifications, and executable code implementations across all 10 foundational quant texts in `SupaTrader`.

---

## 1. Primary Textbooks & Extraction Status

| ID | Title | Author(s) | Primary Domain | Test Coverage | Status |
|---|---|---|---|---|---|
| **B1** | *Advances in Financial Machine Learning* | Marcos López de Prado | Data Structures, Labeling, CPCV, Sizing | 37 Tests | **100% EXHAUSTIVE** |
| **B2** | *Trades, Quotes and Prices: Financial Markets Under the Microscope* | Jean-Philippe Bouchaud et al. | Microstructure, OFI, Hawkes, Propagator | 8 Tests | **100% EXHAUSTIVE** |
| **B3** | *Algorithmic and High-Frequency Trading* | Álvaro Cartea, Sebastian Jaimungal, José Penalva | Optimal Execution, Market Making, OU | 6 Tests | **100% EXHAUSTIVE** |
| **B4** | *Machine Learning for Asset Managers* | Marcos López de Prado | Marcenko-Pastur Denoising, NCO, Trend-Scanning | 3 Tests | **100% EXHAUSTIVE** |
| **B5 & B7** | *Quantitative Trading* & *Algorithmic Trading* | Ernest P. Chan | Dynamic Kalman Filter, Cointegration, Half-Life | 2 Tests | **100% EXHAUSTIVE** |
| **B6** | *Market Microstructure in Practice* | Charles-Albert Lehalle, Sophie Laruelle | Queue Depletion, Latency, Optimal Liquidation | Covered in B2/B3 | **100% EXHAUSTIVE** |
| **B8** | *Analysis of Financial Time Series* | Ruey S. Tsay | GARCH(1,1) Volatility, VaR & CVaR | 2 Tests | **100% EXHAUSTIVE** |
| **B9** | *The Kelly Capital Growth Investment Criterion* | Leonard C. MacLean, Edward O. Thorp, William T. Ziemba | Continuous Multi-Asset Kelly, Drawdown Limits | 1 Test | **100% EXHAUSTIVE** |
| **B10** | *Superforecasting: The Art and Science of Prediction* | Philip E. Tetlock, Dan Gardner | Brier Score Decomposition, Platt Scaling | 2 Tests | **100% EXHAUSTIVE** |

**Total Test Suite:** `61 passed in 1.67s`

---

## 2. Master Module Map in `SupaTrader`

### A. Data Structuring & Sampling (`src/features/`)
- `bars.py`: Standard (Tick, Volume, Dollar) & Information-Driven (TIBs, VIBs, DIBs, Runs Bars).
- `cusum.py`: Symmetric CUSUM Quality Control Filter with Dynamic Volatility.
- `etf_trick.py`: The ETF Trick (Dynamic Spreads with Carry & Friction) & PCA Risk Allocation.
- `stationarity.py`: Fixed-Width Window Fractional Differentiation (FFD) & Optimal $d^*$ Search.
- `order_flow.py`: Level-1 & Multi-Level Order Flow Imbalance (OFI), Micro-Price & Book Depth Skew.
- `hawkes.py`: Univariate & Bivariate Hawkes Self-Exciting Process & Branching Ratio $\eta$.
- `microstructure.py`: Corwin-Schultz & Roll Spreads, Kyle's $\lambda$, Amihud Illiquidity, VPIN Flow Toxicity.
- `microstructure_noise.py`: Volatility Signature Plots $V(	au)$ & The Epps Effect.
- `queue_dynamics.py`: Queue Depletion First-Passage Times & Santa Fe Zero-Intelligence Equilibrium.
- `seasonality.py`: Diurnal Intraday Volume/Spread Profiling & Deseasonalization.
- `ou_process.py` & `cointegration.py`: Ornstein-Uhlenbeck Process Calibration & Engle-Granger Cointegration.
- `kalman_filter.py`: Online 2-State Kalman Filter Tracking Dynamic Hedge Ratio $eta_t$ & Z-Score.
- `garch_vol.py`: Maximum Likelihood GARCH(1,1) Conditional Volatility Forecasting.
- `entropy.py`: Shannon Entropy & Kontoyiannis / Lempel-Ziv Order Flow Bitstream Compressibility.
- `structural_breaks.py`: Supremum Augmented Dickey-Fuller (SADF) Explosive Bubble Detection.

### B. Labeling & Meta-Modeling (`src/labeling/` & `src/models/`)
- `volatility.py`: Exponentially Weighted Daily/Bar Volatility $\sigma_t$.
- `triple_barrier.py`: Triple-Barrier Horizon Generator (Profit-Taking, Stop-Loss, Vertical Expiration).
- `meta_labeling.py`: Binary Meta-Label Transformer & Underpopulated Label Pruner.
- `trend_scanning.py`: $t$-Statistic Maximization Trend-Scanning Labels.
- `weights.py`: Label Concurrency, Average Uniqueness, Return Attribution, and Time Decay.
- `bootstrap.py`: Sequential Bootstrap Sampler for Overlapping Financial Data.
- `synthetic_data.py`: Exact Discrete Ornstein-Uhlenbeck & Heston Stochastic Volatility Simulation.
- `strategy_risk.py`: Strategy Risk Geometry, Implied Precision $p^*$, and Required Betting Frequency $n^*$.
- `tuning.py`: Log-Uniform Continuous Distribution & Purged Randomized Search CV.
- `calibration.py`: Brier Score Murphy Decomposition & Platt Scaling for Prediction Markets.

### C. Validation & Overfitting Controls (`src/validation/`)
- `cross_validation.py`: `PurgedKFold` & `CombinatorialPurgedKFold` (CPCV Path Stitcher).
- `feature_importance.py`: Purged Mean Decrease Accuracy (MDA) & Single Feature Importance (SFI).
- `backtest_stats.py`: Probabilistic Sharpe Ratio (PSR), Deflated Sharpe Ratio (DSR), HHI Concentration, Max Drawdown & Time Under Water (TuW).

### D. Sizing, Risk & Optimal Execution (`src/risk/` & `src/execution/`)
- `sizing.py`: Sigmoid Probability-to-Size Mapper, Active Bet Averaging, Step Quantizer.
- `multi_asset_kelly.py`: Continuous Multi-Asset Constrained Kelly Optimization.
- `hrp.py`: Hierarchical Risk Parity (HRP) Matrix Tree Linkage & Recursive Bisection.
- `denoise.py`: Marcenko-Pastur Covariance Denoising & Market Detoning.
- `nco.py`: Nested Clustered Optimization (NCO) Robust Portfolio Engine.
- `var_cvar.py`: Historical, Parametric, and Cornish-Fisher Value at Risk (VaR) & Expected Shortfall (CVaR).
- `optimal_execution.py`: Almgren-Chriss Optimal Liquidation Trajectory (Temporary vs Permanent Impact).
- `optimal_execution_alpha.py`: Almgren-Chriss Trajectory with Directional Alpha / Drift.
- `impact_model.py`: The Universal Square-Root Law of Market Impact $I(Q) = Y \sigma \sqrt{Q/V}$.
- `market_making.py`: Avellaneda-Stoikov Inventory-Skewed Reservation Prices & Limit Quotes.
- `hybrid_execution.py`: Maker Limit vs Taker Market Order Decision Engine & POV Volume Slicing.
- `propagator.py`: Propagator Model of Transient Price Impact $P_t = P_0 + \sum G(t-s) \epsilon_s v_s$.

### E. Orchestration & Engine (`src/engine/`)
- `parallel.py`: Multiprocessing Task Dispatcher with Contiguous Molecule Partitioning.
