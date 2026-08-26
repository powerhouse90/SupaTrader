# [B3-CH4] Intraday Seasonality & Diurnal U-Curve Modeling

## 1. Metadata
- **Book:** *Algorithmic and High-Frequency Trading*
- **Authors:** Álvaro Cartea, Sebastian Jaimungal, José Penalva
- **Year:** 2015 | **ISBN-13:** 978-1107091146
- **Domain:** Diurnal Dynamics, U-Shaped Seasonality, Volume Profiles

---

## 2. Core Quantitative Formulations

### Diurnal Volume & Volatility Deseasonalization
Intraday trading activity $V(t)$ exhibits a characteristic U-shape (or W-shape in global crypto markets matching NY/London/Tokyo opens):
$$V_d(t) = \bar{V}_d \cdot \phi(t) \cdot \varepsilon_d(t)$$
where $\phi(t)$ is the deterministic seasonal factor satisfying $\frac{1}{T} \int_0^T \phi(t) dt = 1$.

Parametric quadratic/spline formulation:
$$\phi(t) = a_0 + a_1 \left(\frac{t}{T}\right) + a_2 \left(\frac{t}{T}\right)^2 + \sum_{k=1}^K [b_k \cos(2\pi k t/T) + c_k \sin(2\pi k t/T)]$$
