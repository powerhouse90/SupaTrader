# [B2-CH11_12] Order Flow Imbalance (OFI) & The Square-Root Law

## 1. Metadata
- **Book:** *Trades, Quotes and Prices*
- **Authors:** Jean-Philippe Bouchaud et al.
- **Year:** 2018 | **ISBN-13:** 978-1107164994
- **Domain:** Order Flow Imbalance, Price Impact, Metaorder Slippage

---

## 2. Core Quantitative Formulations

### A. Order Flow Imbalance (OFI)
Let $p_t^b, v_t^b$ and $p_t^a, v_t^a$ be best bid and ask price and size at tick $t$.
The net changes in bid and ask depth are:
$$e_t^b = \begin{cases} 
v_t^b & \text{if } p_t^b > p_{t-1}^b \\
v_t^b - v_{t-1}^b & \text{if } p_t^b = p_{t-1}^b \\
-v_{t-1}^b & \text{if } p_t^b < p_{t-1}^b 
\end{cases}$$

$$e_t^a = \begin{cases} 
-v_t^a & \text{if } p_t^a > p_{t-1}^a \\
v_t^a - v_{t-1}^a & \text{if } p_t^a = p_{t-1}^a \\
v_{t-1}^a & \text{if } p_t^a < p_{t-1}^a 
\end{cases}$$

The total **Order Flow Imbalance** is:
$$OFI_t = e_t^b - e_t^a$$

Price change over window $\Delta t$ is linearly driven by cumulative OFI:
$$\Delta P_t = \lambda_{\text{OFI}} \cdot \sum_{\tau \in \Delta t} OFI_\tau + \varepsilon_t$$

---

### B. The Universal Square-Root Law of Market Impact
When executing a metaorder of total size $Q$ into a market with average daily volume (ADV) $V$ and volatility $\sigma$:
$$I_{\text{peak}}(Q) = Y \cdot \sigma \cdot \sqrt{\frac{Q}{V}}$$
where $Y \approx 0.6 \pm 0.1$ is a universal dimensionless constant across all asset classes (equities, futures, crypto perps).

**Expected Slippage Cost:**
$$C_{\text{slippage}}(Q) \approx \frac{1}{2} I_{\text{peak}}(Q) = \frac{Y}{2} \cdot \sigma \cdot \sqrt{\frac{Q}{V}}$$
