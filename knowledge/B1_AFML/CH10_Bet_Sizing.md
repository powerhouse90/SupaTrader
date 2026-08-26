# [B1-CH10] Bet Sizing & Dynamic Position Sizing

## 1. Metadata
- **Book:** *Advances in Financial Machine Learning*
- **Author:** Marcos López de Prado
- **Year:** 2018 | **ISBN-13:** 978-1119482086
- **Domain:** Sizing Optimization, Kelly Multiplier, Inventory Limits

---

## 2. Core Quantitative Thesis

A trading system consists of two distinct questions:
1. **Directional Signal:** What asset to buy or sell? (Primary Model: side $s_t \in \{-1, 1\}$).
2. **Capital Allocation / Bet Sizing:** How much capital to commit? (Meta-Model: predicted probability $p_t = P[y=1 \mid X_t] \in [0, 1]$).

Sizing trades statically (e.g., 100% fixed size on every signal) drastically increases the risk of ruin and sacrifices geometric growth. The position size must be a continuous, monotonic function of model confidence $p_t$.

---

## 3. Mathematical Formulations & Derivations

### A. Sigmoid Probability Sizing
Let $p_t$ be the predicted probability of profit from the meta-model. Let $p_{\text{null}} = 1/2$ (or base rate).
The test statistic $z_t$ is:
$$z_t = \frac{p_t - p_{\text{null}}}{\sqrt{p_t (1 - p_t)}}$$

The continuous position size $m_t \in [-1, 1]$ is:
$$m_t = \text{sign}(s_t) \cdot \left( 2 \cdot \Phi(z_t) - 1 \right)$$
where $\Phi$ is the standard normal cumulative distribution function (CDF).

Alternatively, power-scaled sizing:
$$m_t = s_t \cdot \left| 2 p_t - 1 \right|^\alpha, \quad \alpha \ge 1$$

---

### B. Average Active Bets (Concurrent Position Management)
Because positions are held across time $[t_{i, 0}, t_{i, 1}]$, multiple signals may be active concurrently.
Let $A_t = \{ i \mid t_{i, 0} \le t \le t_{i, 1} \}$ be the set of active bets at time $t$.
The realized portfolio leverage target is:
$$L_t = \frac{1}{|A_t|} \sum_{i \in A_t} m_i$$

---

### C. Step Discretization & Friction Control
To avoid continuous micro-rebalancing and unnecessary taker fees, the target position is rounded to discrete step size $\Delta m$ (e.g. $\Delta m = 0.05$):
$$\tilde{m}_t = \text{round}\left( \frac{m_t}{\Delta m} \right) \cdot \Delta m$$

---

## 4. Target Codebase Module
- `src/risk/sizing.py`: Probability-to-size mapper, concurrent bet averager, step quantizer, and continuous Kelly sizing.
