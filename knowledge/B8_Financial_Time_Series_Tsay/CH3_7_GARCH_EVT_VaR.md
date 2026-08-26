# [B8-CH3_7] GARCH Volatility Modeling, VaR & Extreme Value Theory (EVT)

## 1. Metadata
- **Book:** *Analysis of Financial Time Series (3rd Edition)*
- **Author:** Ruey S. Tsay
- **Year:** 2010 | **ISBN-13:** 978-0470414354
- **Domain:** Volatility Clustering, GARCH, Extreme Value Theory, Tail Risk

---

## 2. Core Quantitative Formulations

### A. GARCH(1,1) Conditional Volatility
$$r_t = \mu + a_t, \quad a_t = \sigma_t \varepsilon_t, \quad \varepsilon_t \sim \text{IID}(0, 1)$$
$$\sigma_t^2 = \omega + \alpha a_{t-1}^2 + \beta \sigma_{t-1}^2$$
with unconditional long-term variance $\bar{\sigma}^2 = \frac{\omega}{1 - \alpha - \beta}$ (stationarity condition $\alpha + \beta < 1$).

### B. GJR-GARCH Asymmetric Leverage Effect
Crypto and equity sell-offs generate significantly higher volatility than equal-sized rallies:
$$\sigma_t^2 = \omega + (\alpha + \gamma \cdot 1_{a_{t-1} < 0}) a_{t-1}^2 + \beta \sigma_{t-1}^2$$

### C. Value at Risk (VaR) & Expected Shortfall (CVaR)
For confidence level $1 - \alpha$ (e.g. 99%):
$$\text{VaR}_\alpha(t) = -(\mu_t + z_\alpha \sigma_t)$$
$$\text{CVaR}_\alpha(t) = -\mathbb{E}[r_t \mid r_t \le -\text{VaR}_\alpha(t)] = \mu_t + \sigma_t \frac{\phi(z_\alpha)}{\alpha}$$
