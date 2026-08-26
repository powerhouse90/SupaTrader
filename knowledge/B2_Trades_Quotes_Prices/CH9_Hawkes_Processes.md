# [B2-CH9] Time Clustering & Hawkes Processes

## 1. Metadata
- **Book:** *Trades, Quotes and Prices*
- **Authors:** Jean-Philippe Bouchaud et al.
- **Year:** 2018 | **ISBN-13:** 978-1107164994
- **Domain:** Point Processes, Self-Exciting Intensity, Liquidation Cascades

---

## 2. Core Quantitative Formulations

### A. Univariate Hawkes Process
The conditional intensity $\lambda(t)$ of trade arrivals given historical trade timestamps $\{t_i\}_{t_i < t}$ is:
$$\lambda(t) = \mu + \sum_{t_i < t} \alpha e^{-\beta(t - t_i)}$$
where:
- $\mu > 0$: Baseline exogenous order arrival rate.
- $\alpha \ge 0$: Excitation amplitude per arrival.
- $\beta > 0$: Exponential decay rate of memory.

### B. Branching Ratio & Endogeneity / Cascade Risk
The **Branching Ratio** $\eta$ represents the average number of child trades triggered by a single parent trade:
$$\eta = \frac{\alpha}{\beta}$$
- If $\eta < 1$: Subcritical system (stable order flow).
- If $\eta \to 1^-$: **Near-critical system (High endogeneity, extreme vulnerability to liquidation cascades & flash crashes).**
- If $\eta \ge 1$: Supercritical (explosive runaway cascade).

In crypto perps, tracking rolling $\eta_t$ detects cascading liquidations in real time.
