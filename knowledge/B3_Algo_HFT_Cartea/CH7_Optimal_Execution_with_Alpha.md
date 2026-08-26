# [B3-CH7] Optimal Execution with Short-Term Alpha / Drift

## 1. Metadata
- **Book:** *Algorithmic and High-Frequency Trading*
- **Authors:** Álvaro Cartea et al.
- **Year:** 2015 | **ISBN-13:** 978-1107091146
- **Domain:** Directional Execution, Alpha Decay, Drift-Adjusted Trajectories

---

## 2. Core Quantitative Formulations

### Almgren-Chriss with Short-Term Predictor $\alpha_t$
When a trader possesses a short-term directional alpha signal $\alpha_t$ (e.g. from order flow imbalance OFI or funding velocity) decaying at rate $\rho$:
$$d\alpha_t = -\rho \alpha_t dt + \sigma_\alpha dW_t^\alpha$$
$$dS_t = (\alpha_t - \gamma \nu_t) dt + \sigma dW_t$$

The drift-adjusted optimal inventory trajectory $q_t^*$ is:
$$q_t^* = Q \frac{\sinh(\kappa(T - t))}{\sinh(\kappa T)} + \frac{\alpha_0}{\eta (\kappa^2 - \rho^2)} \left[ \frac{\sinh(\kappa(T-t))}{\sinh(\kappa T)} (\kappa \cosh(\kappa T) + \rho \sinh(\kappa T)) - (\kappa \cosh(\kappa(T-t)) + \rho \sinh(\kappa(T-t))) \right]$$
- If buying ($Q < 0$) and $\alpha_t > 0$ (bullish drift): Execution is front-loaded to capture price before it rises.
- If buying and $\alpha_t < 0$ (bearish drift): Execution is delayed to buy lower.
