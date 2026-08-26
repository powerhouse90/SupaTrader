# [B3-CH6] Optimal Execution & Trajectory Optimization (Almgren-Chriss)

## 1. Metadata
- **Book:** *Algorithmic and High-Frequency Trading*
- **Authors:** Álvaro Cartea, Sebastian Jaimungal, José Penalva
- **Year:** 2015 | **ISBN-13:** 978-1107091146
- **Domain:** Optimal Execution, Inventory Risk Penalty, Transaction Cost Minimization

---

## 2. Core Quantitative Formulations

### A. The Execution Objective
A trader wants to liquidate $Q$ units of an asset over horizon $T$.
Let $q_t$ be remaining inventory at time $t \in [0, T]$ with trading speed $\nu_t = -\dot{q}_t$.

The mid-price $S_t$ satisfies:
$$dS_t = -\gamma \nu_t dt + \sigma dW_t$$
where $\gamma$ is permanent market impact.

The executed price $\tilde{S}_t$ experiences temporary impact $\eta \nu_t$:
$$\tilde{S}_t = S_t - \eta \nu_t$$

The trader maximizes expected terminal wealth while penalizing running inventory risk ($\phi q_t^2$):
$$\max_{\nu} \mathbb{E}\left[ \int_0^T \left( \tilde{S}_t \nu_t - \phi q_t^2 \right) dt + q_T (S_T - \alpha q_T) \right]$$

---

### B. Analytical Optimal Inventory Trajectory
The closed-form optimal inventory path $q_t^*$ is:
$$q_t^* = Q \cdot \frac{\sinh(\kappa (T - t))}{\sinh(\kappa T)}$$
where:
$$\kappa = \sqrt{\frac{\phi}{\eta}}$$
- $\phi$: Inventory risk aversion parameter.
- $\eta$: Temporary price impact parameter.

The optimal trading rate $\nu_t^*$ is:
$$\nu_t^* = -\dot{q}_t^* = \kappa Q \cdot \frac{\cosh(\kappa (T - t))}{\sinh(\kappa T)}$$
