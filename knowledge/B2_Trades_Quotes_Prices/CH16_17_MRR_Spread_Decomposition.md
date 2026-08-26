# [B2-CH16_17] The MRR Bid-Ask Spread Decomposition

## 1. Metadata
- **Book:** *Trades, Quotes and Prices*
- **Authors:** Jean-Philippe Bouchaud et al.
- **Year:** 2018 | **ISBN-13:** 978-1107164994
- **Domain:** Spread Econometrics, Adverse Selection, Order Processing Friction

---

## 2. Core Quantitative Formulations

### Madhavan-Richardson-Roomans (MRR, 1997) Structural Econometric Model
Decomposes observed trade-by-trade price changes into:
1. **$\theta$ (Adverse Selection / Information Fraction)**
2. **$\phi$ (Order Processing Cost / Transitory Friction)**
3. **$\rho$ (Order Sign First-Order Autocorrelation)**

$$\Delta P_t = (\phi + \theta) \epsilon_t - (\phi + \rho \theta) \epsilon_{t-1} + u_t$$
Estimating via OLS:
$$\Delta P_t = \beta_1 \epsilon_t + \beta_2 \epsilon_{t-1} + u_t$$
$$\rho = \text{Corr}(\epsilon_t, \epsilon_{t-1})$$
$$\theta = \frac{\beta_1 + \beta_2}{1 - \rho}, \quad \phi = \beta_1 - \theta$$
Total Spread $S = 2(\phi + \theta)$.
