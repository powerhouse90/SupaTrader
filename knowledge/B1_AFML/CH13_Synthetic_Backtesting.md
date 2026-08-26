# [B1-CH13] Backtesting on Synthetic Data & Regime Generation

## 1. Metadata
- **Book:** *Advances in Financial Machine Learning*
- **Author:** Marcos López de Prado
- **Year:** 2018 | **ISBN-13:** 978-1119482086
- **Domain:** Synthetic Simulation, Path Generation, Regime Stress-Testing

---

## 2. Core Quantitative Formulations

### A. Ornstein-Uhlenbeck (OU) Path Simulation
Generating mean-reverting price processes with controlled half-life and equilibrium:
$$S_{t+\Delta t} = S_t e^{-\theta \Delta t} + \mu (1 - e^{-\theta \Delta t}) + \sigma \sqrt{\frac{1 - e^{-2\theta \Delta t}}{2\theta}} \cdot Z_t, \quad Z_t \sim \mathcal{N}(0, 1)$$

### B. Heston Stochastic Volatility Jump Process
Simulating leverage effect and volatility clustering:
$$dS_t = \mu S_t dt + \sqrt{v_t} S_t dW_t^S + J_t dN_t$$
$$dv_t = \kappa (\bar{v} - v_t) dt + \xi \sqrt{v_t} dW_t^v$$
where $\text{Corr}(dW^S, dW^v) = \rho < 0$.
