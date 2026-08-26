# [B1-CH2] Financial Data Structures & Information-Driven Sampling

## 1. Metadata
- **Book:** *Advances in Financial Machine Learning*
- **Author:** Marcos López de Prado
- **Year:** 2018 | **ISBN-13:** 978-1119482086
- **Domain:** Data Ingestion, Sampling Invariants, Event Generation

---

## 2. Core Quantitative Thesis

Standard time-sampled bars (1-minute, 5-minute, 1-hour, 1-day) are an arbitrary artifact of pre-computer manual accounting. In financial markets:
1. **Time bars violate Gaussian assumptions:** Financial markets do not process information at a constant chronological clock. High activity periods (macro news, market open, liquidation cascades) have massive trade clustering, while night sessions are sparse. Sampling by clock time produces **heteroscedasticity, non-normal returns, and fat tails**.
2. **Information-driven / Transaction-driven sampling restores statistical properties:** Sampling by **Volume**, **Dollar Value**, or **Order Imbalance** yields returns that are significantly closer to an IID Gaussian distribution, stabilizing the variance per bar.
3. **Dollar Bars are superior for multi-period & cross-asset modeling:** When the price of Bitcoin changes from \$10,000 to \$100,000, a "1000 tick" or "1000 BTC volume" bar represents 10x more market capital. Dollar bars dynamically adjust to price inflation and volatility regimes.

---

## 3. Mathematical Formulations & Derivations

### A. The Tick Rule (Sign Classifier)
Given a sequence of trade prices $\{p_t\}_{t=1}^T$, the tick direction $b_t \in \{-1, 1\}$ is:
$$b_t = \begin{cases} b_{t-1} & \text{if } \Delta p_t = 0 \\ \frac{|\Delta p_t|}{\Delta p_t} = \text{sign}(\Delta p_t) & \text{if } \Delta p_t \neq 0 \end{cases}$$
with $b_0 = 1$ if undefined.

---

### B. Standard Bars

Let $t$ index raw ticks, where tick $t$ has price $p_t$, volume $v_t$, and dollar value $dv_t = p_t v_t$. A bar $B_k$ is formed over tick range $[t_{k-1} + 1, t_k]$:

1. **Tick Bars:** Sample every $N$ ticks:
   $$t_k = \arg\min_t \{ t - t_{k-1} = N \}$$
2. **Volume Bars:** Sample every constant volume threshold $V$:
   $$\sum_{t=t_{k-1}+1}^{t_k} v_t \ge V$$
3. **Dollar Bars:** Sample every constant dollar value threshold $D$:
   $$\sum_{t=t_{k-1}+1}^{t_k} p_t v_t \ge D$$

For each generated bar $B_k$, the standard OHLCV + VWAP tuple is computed:
- **Open:** $p_{t_{k-1}+1}$
- **High:** $\max_{t \in [t_{k-1}+1, t_k]} (p_t)$
- **Low:** $\min_{t \in [t_{k-1}+1, t_k]} (p_t)$
- **Close:** $p_{t_k}$
- **Volume:** $\sum_{t} v_t$
- **Dollar Volume:** $\sum_{t} p_t v_t$
- **VWAP:** $\frac{\sum_t p_t v_t}{\sum_t v_t}$
- **Tick Count:** $t_k - t_{k-1}$

---

### C. Information-Driven Bars

Information-driven bars sample dynamically according to the arrival of informed traders (microstructure order flow imbalance).

#### 1. Tick Imbalance Bars (TIBs)
Accumulated tick imbalance:
$$\theta_T = \sum_{t=1}^T b_t$$
Sample a bar at index $T^*$ when:
$$T^* = \arg\min_T \left\{ |\theta_T| \ge E_0[T] \cdot |2 P[b_t = 1] - 1| \right\}$$
where:
- $E_0[T]$ is the exponentially weighted moving average (EWMA) of bar lengths from previous bars.
- $2 P[b_t = 1] - 1 = E[b_t]$ is the EWMA of tick signs.

#### 2. Volume & Dollar Imbalance Bars (VIBs / DIBs)
Accumulated dollar imbalance:
$$\theta_T = \sum_{t=1}^T b_t \cdot (p_t v_t)$$
Sample a bar at index $T^*$ when:
$$T^* = \arg\min_T \left\{ |\theta_T| \ge E_0[T] \cdot \left| 2 v^+_{\$} - E[p_t v_t] \right| \right\}$$
where $v^+_{\$} = P[b_t = 1] E[p_t v_t \mid b_t = 1]$ is the expected dollar volume of buyer-initiated ticks.

#### 3. Dollar Runs Bars (DRBs)
Monitors the sequence length of buy runs vs sell runs:
$$\theta_T = \max \left( \sum_{t \mid b_t = 1}^T p_t v_t, \sum_{t \mid b_t = -1}^T p_t v_t \right)$$
Sample a bar at index $T^*$ when:
$$T^* = \arg\min_T \left\{ \theta_T \ge E_0[T] \cdot \max\left( P[b_t = 1] E[dv_t \mid b_t = 1], (1 - P[b_t = 1]) E[dv_t \mid b_t = -1] \right) \right\}$$

---

### D. Event-Based Sampling: The Symmetric CUSUM Filter

To detect quality shifts in price series without sampling redundant noise, we use the **Symmetric Cumulative Sum (CUSUM) Filter**.

Given a continuous target series $y_t$ (e.g. log prices $y_t = \ln p_t$ or cumulative returns):
$$S_t^+ = \max\left(0, S_{t-1}^+ + y_t - E_{t-1}[y_t]\right)$$
$$S_t^- = \min\left(0, S_{t-1}^- + y_t - E_{t-1}[y_t]\right)$$

When $E_{t-1}[y_t] = y_{t-1}$ (martingale assumption):
$$\Delta y_t = y_t - y_{t-1}$$
$$S_t^+ = \max(0, S_{t-1}^+ + \Delta y_t)$$
$$S_t^- = \min(0, S_{t-1}^- + \Delta y_t)$$

**Trigger Condition:**
A sampling timestamp event $t^*$ is logged when:
$$\max\left(S_t^+, -S_t^-\right) \ge h$$
where $h$ is a volatility-adjusted threshold ($h = \alpha \cdot \sigma_t$). Upon triggering, $S_{t^*}^+$ or $S_{t^*}^-$ is reset to $0$.

---

### E. Multi-Product Series: The ETF Trick & PCA Risk Allocations

#### 1. The ETF Trick (Dynamic Spread Rebalancing with Friction)
Constructs a single non-negative synthetic asset representing an $N$-instrument spread with dynamic weights $\omega_{i, t}$, cash flow / funding $d_{i, t}$, and trading costs $c_{i, t}$:
$$K_t = K_{t-1} \cdot \left[ 1 + \sum_{i=1}^N \omega_{i, t-1} \left( \frac{P_{i, t} + d_{i, t} - c_{i, t}}{P_{i, t-1}} - 1 \right) \right]$$

#### 2. PCA Risk-Weighted Allocation
Given a covariance matrix $\Sigma$ of asset returns:
$$\Sigma = V \Lambda V^T$$
where $\Lambda = \text{diag}(\lambda_1, \dots, \lambda_N)$ sorted descending. For a target risk distribution $r \in \mathbb{R}^N$ matching target volatility $\sigma_{\text{target}}$:
$$\text{loads} = \sigma_{\text{target}} \sqrt{\frac{r}{\Lambda}}$$
$$\omega = V \cdot \text{loads}$$

---

## 4. Formal Data Contract (I/O Specification)

### Input Data Primitives (Raw Tick Stream)
```json
{
  "timestamp_ns": "int64",
  "symbol": "string",
  "price": "float64",
  "size": "float64",
  "side": "int8 (-1 for sell, 1 for buy, 0 for unknown)",
  "tick_id": "string"
}
```

### Output Bar Schema
```json
{
  "timestamp_open": "int64",
  "timestamp_close": "int64",
  "symbol": "string",
  "open": "float64",
  "high": "float64",
  "low": "float64",
  "close": "float64",
  "volume": "float64",
  "dollar_volume": "float64",
  "vwap": "float64",
  "tick_count": "int32",
  "buy_volume": "float64",
  "sell_volume": "float64",
  "bar_type": "string"
}
```

---

## 5. Invariants & Failure Modes

1. **Timestamp Monotonicity:** Raw tick stream timestamps must be strictly non-decreasing.
2. **Zero-Volume Anomaly:** Bars must never have $V \le 0$ or $DV \le 0$.
3. **Threshold Calibration:** For Dollar Bars, $D$ should be calibrated such that average bars per day $\approx 50-200$ to ensure statistical stability without oversampling microstructure noise.
4. **CUSUM Zero-Reset:** When CUSUM threshold $h$ is reached, the cumulative sum $S_t$ must be reset to zero immediately to prevent duplicate event cascading.

---

## 6. Target Codebase Modules
- `src/features/bars.py`: Standard (Tick, Volume, Dollar) & Information-Driven (Imbalance, Runs) Bar aggregators.
- `src/features/cusum.py`: Symmetric CUSUM event filter with dynamic rolling volatility threshold.
- `src/features/etf_trick.py`: Synthetic spread index builder with funding and transaction cost deductions.
- `tests/test_b1_ch2_bars.py`: Property-based unit test verifying tick rule, dollar bar invariance, and CUSUM resets.
