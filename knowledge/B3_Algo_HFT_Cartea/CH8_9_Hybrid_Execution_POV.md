# [B3-CH8_9] Hybrid Execution & Volume-Targeting (POV / VWAP)

## 1. Metadata
- **Book:** *Algorithmic and High-Frequency Trading*
- **Authors:** Álvaro Cartea et al.
- **Year:** 2015 | **ISBN-13:** 978-1107091146
- **Domain:** Hybrid Limit/Market Orders, POV, VWAP Tracking

---

## 2. Core Quantitative Formulations

### A. Percentage of Volume (POV) Target
Targeting constant market volume participation rate $\rho_{\text{POV}} \in (0, 1)$:
$$\nu_t = \frac{\rho_{\text{POV}}}{1 - \rho_{\text{POV}}} \cdot V_t^{\text{market}}$$

### B. Limit vs. Market Order Execution Boundary
Given fill arrival intensity $\lambda(\delta) = A e^{-k \delta}$ and adverse selection price penalty $\Delta S_{\text{adv}}$:
Place a passive limit order at distance $\delta^*$ as long as:
$$\text{Expected Cost}(\text{Limit}) = \delta^* + \mathbb{E}[\Delta S_{\text{adv}}] < \frac{S_t}{2} + \eta \nu_t \quad (\text{Taker Market Order Cost})$$
Otherwise, cross the spread with an aggressive market order.
