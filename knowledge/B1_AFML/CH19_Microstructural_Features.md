# [B1-CH19] Microstructural Features

## 1. Metadata
- **Book:** *Advances in Financial Machine Learning*
- **Author:** Marcos López de Prado
- **Year:** 2018 | **ISBN-13:** 978-1119482086
- **Domain:** Microstructure Features, Spread Estimation, Toxicity (VPIN)

---

## 2. Core Quantitative Formulations

### A. Corwin-Schultz Bid-Ask Spread Estimator (Snippet 19.1)
Estimates high-frequency effective bid-ask spread using only high and low prices over 2-period windows:
$$\gamma = \left[ \ln\left( \frac{\max(H_t, H_{t-1})}{\min(L_t, L_{t-1})} \right) \right]^2$$
$$\beta = \left[ \ln\left( \frac{H_t}{L_t} \right) \right]^2 + \left[ \ln\left( \frac{H_{t-1}}{L_{t-1}} \right) \right]^2$$
$$\alpha = \frac{\sqrt{2\beta} - \sqrt{\beta}}{3 - 2\sqrt{2}} - \sqrt{\frac{\gamma}{3 - 2\sqrt{2}}}$$
$$\text{Spread} = \frac{2 (e^\alpha - 1)}{1 + e^\alpha}$$

### B. Roll Model Effective Spread
$$\text{Spread}_{\text{Roll}} = 2 \sqrt{\max\left(0, -\text{Cov}(\Delta p_t, \Delta p_{t-1})\right)}$$

### C. Volume-Synchronized Probability of Toxicity (VPIN)
Over volume buckets of size $V$:
$$VPIN = \frac{\sum_{\tau=1}^N |V_\tau^B - V_\tau^S|}{N \cdot V}$$
where $V_\tau^B, V_\tau^S$ are taker buy and sell volumes in bucket $\tau$.

---

## 3. Target Codebase Module
- `src/features/microstructure.py`: Corwin-Schultz spread, Roll effective spread, Amihud illiquidity, VPIN.
