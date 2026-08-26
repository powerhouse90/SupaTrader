# [B1-CH5] Fractionally Differentiated Features

## 1. Metadata
- **Book:** *Advances in Financial Machine Learning*
- **Author:** Marcos López de Prado
- **Year:** 2018 | **ISBN-13:** 978-1119482086
- **Domain:** Time Series Stationarity, Memory Preservation, Feature Engineering

---

## 2. Core Quantitative Thesis

In standard econometrics and ML pipelines, practitioners face a false dichotomy:
1. **Raw Prices ($d = 0$):** Retain 100% memory of past prices (critical for finding support/resistance, mean-reversion levels, macro trends), but are **non-stationary ($I(1)$)**, causing spurious regressions and violating Gauss-Markov assumptions.
2. **Integer Differencing ($d = 1$, Return Series):** Achieves **stationarity ($I(0)$)**, but **completely destroys memory**. The model is blind to absolute price levels, long-term cycles, and structural regimes.

### The Solution: Fractional Differentiation ($0 < d < 1$)
Fractional differentiation allows the researcher to difference a time series by a real number $d \in (0, 1)$. We find the **minimum $d^*$** that passes the Augmented Dickey-Fuller (ADF) stationarity test ($p < 0.05$) while **preserving maximal correlation with the original series $\rho(X, \tilde{X}^{(d)})$**.

---

## 3. Mathematical Formulations & Derivations

### A. Binomial Series Expansion
The fractional differencing operator $(1 - B)^d$ is expanded as a formal power series:
$$(1 - B)^d = \sum_{k=0}^\infty (-1)^k \binom{d}{k} B^k = 1 - d B + \frac{d(d-1)}{2!} B^2 - \frac{d(d-1)(d-2)}{3!} B^3 + \dots$$

The sequence of weights $\{\omega_k\}_{k=0}^\infty$ is generated recursively:
$$\omega_0 = 1$$
$$\omega_k = -\omega_{k-1} \cdot \frac{d - k + 1}{k}, \quad k \ge 1$$

---

### B. Fixed-Width Window Fractional Differentiation (FFD)

In practical computing, older weights $\omega_k$ decay towards zero. To avoid an expanding window that induces non-uniform memory lengths, we define a weight threshold $\tau \approx 10^{-4}$ or $10^{-5}$ such that:
$$k^* = \min \left\{ k \mid |\omega_k| < \tau \right\}$$

The fractionally differentiated series $\tilde{X}_t^{(d)}$ is computed as a fixed-length dot product:
$$\tilde{X}_t^{(d)} = \sum_{k=0}^{k^*} \omega_k X_{t-k}$$

---

### C. Optimization of Minimum $d^*$ (ADF Stationarity vs Memory Preservation)

For a candidate grid $d \in [0, 1]$ (e.g. $d \in [0.0, 0.05, 0.10, \dots, 1.0]$):
1. Compute $\tilde{X}^{(d)}$ using FFD.
2. Run Augmented Dickey-Fuller (ADF) test:
   $$\Delta \tilde{X}_t = \alpha + \beta \tilde{X}_{t-1} + \sum_{i=1}^p \gamma_i \Delta \tilde{X}_{t-i} + \varepsilon_t$$
3. Compute Pearson correlation with original series: $\rho(X, \tilde{X}^{(d)})$.
4. Optimal $d^*$ is the minimum $d$ such that $p_{\text{ADF}}(\tilde{X}^{(d)}) \le 0.05$.

---

## 4. Formal Data Contract (I/O Specification)

### Input
- `series`: pd.Series of prices or non-stationary features
- `d`: Fractional differencing parameter $d \in [0, 1]$
- `threshold`: Weight cutoff threshold $\tau$ (default $10^{-4}$)

### Output
- `frac_diff_series`: Stationary pd.Series preserving long-term memory

---

## 5. Target Codebase Modules
- `src/features/stationarity.py`: Fractional weights generator, expanding and fixed-window FFD transformer, and optimal $d^*$ solver via ADF grid search.
- `tests/test_b1_ch5_fracdiff.py`: Unit test verifying weight convergence, mathematical recursion, and ADF stationarity.
