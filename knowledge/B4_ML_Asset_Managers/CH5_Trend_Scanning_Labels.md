# [B4-CH5] The Trend-Scanning Labeling Method

## 1. Metadata
- **Book:** *Machine Learning for Asset Managers*
- **Author:** Marcos López de Prado
- **Year:** 2020 | **ISBN-13:** 978-1108792899
- **Domain:** Supervised Labeling, Trend-Scanning, t-Value Maximization

---

## 2. Core Quantitative Formulations

### Trend-Scanning Algorithm
Instead of arbitrary fixed return thresholds, Trend-Scanning fits linear time trends over expanding/rolling windows $L \in [L_{\text{min}}, L_{\text{max}}]$:
$$p_{t+l} = \alpha + \beta_l \cdot l + \varepsilon_l, \quad l = 0, 1, \dots, L$$

For each horizon $L$, compute the OLS $t$-statistic on the slope coefficient:
$$t_{\hat{\beta}_L} = \frac{\hat{\beta}_L}{\text{SE}(\hat{\beta}_L)}$$

The optimal label horizon $L^*$ is chosen as:
$$L^* = \arg\max_{L \in [L_{\text{min}}, L_{\text{max}}]} \left| t_{\hat{\beta}_L} \right|$$

**Label Assignment:**
$$y_t = \text{sign}\left( t_{\hat{\beta}_{L^*}} \right) \in \{-1, 1\}$$
with sample weight proportional to $\left| t_{\hat{\beta}_{L^*}} \right|$.
