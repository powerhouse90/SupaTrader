# [B7-CH3] Dynamic Linear Regression via the Kalman Filter

## 1. Metadata
- **Book:** *Algorithmic Trading: Winning Strategies and Their Rationale*
- **Author:** Ernest P. Chan
- **Year:** 2013 | **ISBN-13:** 978-1118460146
- **Domain:** State-Space Models, Dynamic Hedge Ratios, Online Learning

---

## 2. Core Quantitative Formulations

### State-Space Model for Pairs Trading
Static OLS hedge ratios fail due to structural regime drift. The Kalman Filter updates the hedge ratio $\beta_t$ and intercept $\alpha_t$ recursively at each tick/bar without lookahead bias.

**State Equation (Hidden parameter drift):**
$$\theta_t = \begin{pmatrix} \beta_t \\ \alpha_t \end{pmatrix} = \theta_{t-1} + w_t, \quad w_t \sim \mathcal{N}(0, W)$$
where $W = \text{diag}(\delta_w / (1 - \delta_w)) \cdot R_{t-1}$ (covariance noise).

**Measurement Equation:**
$$y_t = x_t^T \theta_t + v_t, \quad v_t \sim \mathcal{N}(0, V)$$
where $x_t = \begin{pmatrix} p_{2, t} \\ 1 \end{pmatrix}$ and $y_t = p_{1, t}$.

**Recursive Update Equations:**
1. **Prior State & Covariance:**
   $$\hat{\theta}_{t|t-1} = \hat{\theta}_{t-1|t-1}, \quad R_{t|t-1} = R_{t-1|t-1} + W$$
2. **Measurement Prediction Error (Spread Innovation):**
   $$e_t = y_t - x_t^T \hat{\theta}_{t|t-1}$$
3. **Innovation Variance:**
   $$Q_t = x_t^T R_{t|t-1} x_t + V$$
4. **Kalman Gain:**
   $$K_t = R_{t|t-1} x_t Q_t^{-1}$$
5. **Posterior State & Covariance:**
   $$\hat{\theta}_{t|t} = \hat{\theta}_{t|t-1} + K_t e_t$$
   $$R_{t|t} = R_{t|t-1} - K_t x_t^T R_{t|t-1}$$

**Real-Time Z-Score Signal:**
$$Z_t = \frac{e_t}{\sqrt{Q_t}}$$
- Enter Short Spread when $Z_t > +2.0$ (Short asset 1, Long $\beta_t$ of asset 2).
- Enter Long Spread when $Z_t < -2.0$ (Long asset 1, Short $\beta_t$ of asset 2).
- Exit when $Z_t \to 0$.
