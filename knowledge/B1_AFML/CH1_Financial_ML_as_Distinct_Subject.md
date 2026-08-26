# [B1-CH1] Financial Machine Learning as a Distinct Subject

## 1. Metadata
- **Book:** *Advances in Financial Machine Learning*
- **Author:** Marcos López de Prado
- **Year:** 2018 | **ISBN-13:** 978-1119482086
- **Domain:** Institutional Architecture & ML Workflow Invariants

---

## 2. Core Quantitative Thesis
Financial machine learning fails when approached using the standard Silicon Valley or academic paradigm (feeding raw time series directly into off-the-shelf classifiers and evaluating on standard K-Fold CV). 

Finance is not a standard ML classification problem because:
1. **Low Signal-to-Noise Ratio (SNR):** True market alpha is faint and non-stationary.
2. **Path Dependency & Overlapping Labels:** Standard IID (independent and identically distributed) assumptions are violated.
3. **Selection Bias & Multiple Testing:** Testing thousands of parameter combinations on the same historical path guarantees false discoveries (backtest overfitting).
4. **The "Sisyphus Paradigm" (Silo Approach):** Forcing single researchers to find end-to-end alpha produces curve-fitted noise. A robust quantitative system requires a modular **Assembly-Line Architecture** where feature engineering, labeling, sizing, and execution are decoupled.

---

## 3. The Assembly Line Architecture (Harness Invariant)

To prevent overfitting and false discoveries, the harness must enforce a strict separation of concerns across 5 modular stages:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                                 THE ML ASSEMBLY LINE                                   │
└────────────────────────────────────────────────────────────────────────────────────────┘
                                            │
┌───────────────────────────────────────────▼────────────────────────────────────────────┐
│ 1. DATA CURATION & STRUCTURING                                                         │
│    - Raw tick/orderbook ingestion -> Information-driven sampling (Dollar/Imbal Bars)   │
│    - Missing tick handling, latency calibration, corporate/perp funding adjustments     │
└───────────────────────────────────────────┬────────────────────────────────────────────┘
                                            │
┌───────────────────────────────────────────▼────────────────────────────────────────────┐
│ 2. INFORMATION EXTRACTION & FEATURE ENGINEERING                                        │
│    - Fractional differentiation (preserving memory while achieving stationarity)       │
│    - Microstructure feature calculation (OFI, VPIN, Micro-price, Hawkes intensities)   │
│    - Entropy & structural break detection                                              │
└───────────────────────────────────────────┬────────────────────────────────────────────┘
                                            │
┌───────────────────────────────────────────▼────────────────────────────────────────────┐
│ 3. PRIMARY DIRECTIONAL & META-LABELING ENGINE                                          │
│    - Primary Model: Directional / Regime Classifier (Side: {-1, 1})                    │
│    - Meta-Model: Bet Sizing & False Positive Filter (Probability of Profit: [0, 1])    │
└───────────────────────────────────────────┬────────────────────────────────────────────┘
                                            │
┌───────────────────────────────────────────▼────────────────────────────────────────────┐
│ 4. VALIDATION & OVERFITTING CONTROLS                                                   │
│    - Purged & Embargoed Combinatorial Cross-Validation (CPCV)                          │
│    - Deflated Sharpe Ratio (DSR) & Probabilistic Sharpe Ratio (PSR)                    │
│    - Clustered / Mean Decrease Accuracy (MDA) feature importance                       │
└───────────────────────────────────────────┬────────────────────────────────────────────┘
                                            │
┌───────────────────────────────────────────▼────────────────────────────────────────────┐
│ 5. SIZING, RISK ALLOCATION & EXECUTION                                                 │
│    - Continuous / Fractional Kelly criterion with risk penalty                         │
│    - Avellaneda-Stoikov / Almgren-Chriss optimal passive limit order placement         │
│    - Dynamic drawdown circuit breakers                                                 │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 4. Mathematical Invariants & Anti-Patterns

1. **Never Train End-to-End Black Boxes on Raw Prices:** Raw price series $P_t$ are non-stationary ($I(1)$); returns $\Delta P_t$ have zero memory ($I(0)$). Models must operate on fractionally differentiated features $d \in (0, 1)$ or stationary microstructure invariants.
2. **Strict Separation of Side vs. Size (Meta-Labeling Invariant):** Do not ask a single classifier to simultaneously predict direction and position size. The primary model predicts direction; the secondary meta-model predicts execution confidence.
3. **No Unpurged Time-Series Splitting:** Standard train/test splits or random K-folds leak future structural information.
4. **Log All Trial Attempts:** Every backtest run must record trial parameters to compute the **Deflated Sharpe Ratio** and punish multiple testing.

---

## 5. Harness Integration Hook
- **Directory:** `src/engine/`
- **Component:** Workflow orchestrator enforcing pipeline boundaries so strategy generation cannot bypass feature stationarity checks or purged cross-validation.
