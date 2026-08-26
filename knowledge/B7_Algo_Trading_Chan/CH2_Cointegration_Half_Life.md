# [B7-CH2] Cointegration, Engle-Granger & Mean-Reversion Half-Life

## 1. Metadata
- **Book:** *Algorithmic Trading: Winning Strategies and Their Rationale*
- **Author:** Ernest P. Chan
- **Year:** 2013 | **ISBN-13:** 978-1118460146
- **Domain:** Statistical Arbitrage, Cointegration, Mean-Reversion Half-Life

---

## 2. Core Quantitative Formulations

### A. Cointegration (Engle-Granger Two-Step Test)
Two non-stationary $I(1)$ price series $y_t$ and $x_t$ are cointegrated if there exists a hedge ratio $\beta$ such that the linear combination (spread):
$$z_t = y_t - \beta x_t$$
is stationary $I(0)$.

### B. Half-Life of Mean Reversion
Regressing change in spread against lagged spread:
$$\Delta z_t = \lambda z_{t-1} + \mu + \varepsilon_t$$
If $\lambda < 0$, the series is mean-reverting.
The half-life of mean reversion (expected time for spread to revert halfway back to mean) is:
$$\tau_{1/2} = -\frac{\ln(2)}{\lambda}$$
The rolling lookback window for trading indicators (e.g. Bollinger Bands) should be set equal to $\approx \tau_{1/2}$.
