# [B2-CH13_14] The Propagator Model of Transient Price Impact

## 1. Metadata
- **Book:** *Trades, Quotes and Prices*
- **Authors:** Jean-Philippe Bouchaud et al.
- **Year:** 2018 | **ISBN-13:** 978-1107164994
- **Domain:** Transient Price Impact, Market Efficiency, Propagator Kernels

---

## 2. Core Quantitative Formulations

### A. The Bare Propagator Model
Price change is the linear convolution of past trade signs and sizes weighted by a decaying propagator kernel $G(t)$:
$$P_t = P_0 + \sum_{s < t} G(t - s) \cdot (\epsilon_s v_s) + \eta_t$$

### B. Condition for Market Efficiency (Diffusive Prices)
If trade signs have power-law memory $C(\ell) \sim \ell^{-\gamma}$, prices remain a martingale (uncorrelated returns) if and only if the propagator decays as:
$$G(\tau) \sim \Gamma_0 \cdot \tau^{-\beta_G}, \quad \text{where } \beta_G = \frac{1 - \gamma}{2} \approx 0.25$$
