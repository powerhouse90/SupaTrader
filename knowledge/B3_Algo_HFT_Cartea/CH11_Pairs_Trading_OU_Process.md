# [B3-CH11] Pairs Trading & Mean-Reverting Ornstein-Uhlenbeck (OU) Dynamics

## 1. Metadata
- **Book:** *Algorithmic and High-Frequency Trading*
- **Authors:** Álvaro Cartea, Sebastian Jaimungal, José Penalva
- **Year:** 2015 | **ISBN-13:** 978-1107091146
- **Domain:** Statistical Arbitrage, Cointegration, OU Process Calibration

---

## 2. Core Quantitative Formulations

### A. Ornstein-Uhlenbeck (OU) Spread Dynamics
The price spread $X_t = S_t^{(1)} - \beta S_t^{(2)}$ satisfies the stochastic differential equation:
$$dX_t = \theta (\mu - X_t) dt + \sigma_{OU} dW_t$$
where:
- $\theta > 0$: Speed of mean-reversion (half-life $t_{1/2} = \frac{\ln 2}{\theta}$).
- $\mu$: Long-term equilibrium spread level.
- $\sigma_{OU}$: Spread volatility.

---

### B. Discrete AR(1) Parameter Calibration
Calibrated via OLS on discrete observations $\Delta t$:
$$X_{t} = a + b X_{t-1} + \varepsilon_t$$
$$\theta = -\frac{\ln b}{\Delta t}, \quad \mu = \frac{a}{1 - b}, \quad \sigma_{OU} = \text{std}(\varepsilon) \sqrt{\frac{-2 \ln b}{\Delta t (1 - b^2)}}$$
