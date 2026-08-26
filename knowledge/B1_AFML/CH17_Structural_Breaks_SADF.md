# [B1-CH17] Structural Breaks & Explosive Bubble Detection (SADF)

## 1. Metadata
- **Book:** *Advances in Financial Machine Learning*
- **Author:** Marcos López de Prado
- **Year:** 2018 | **ISBN-13:** 978-1119482086
- **Domain:** Regime Shifts, Explosive Autoregressions, Bubble Identification

---

## 2. Core Quantitative Formulations

### Supremum Augmented Dickey-Fuller (SADF) Test
To identify speculative bubbles and liquidation runaways where the autoregressive coefficient $\beta > 0$ in:
$$\Delta y_t = \alpha + \beta y_{t-1} + \sum_{j=1}^k \gamma_j \Delta y_{t-j} + \varepsilon_t$$

We run recursive expanding-window ADF tests for starting sample $r_0$ to current sample $t$:
$$SADF_t = \sup_{r_1 \in [r_0, t]} \left\{ ADF_{r_1, t} \right\}$$
When $SADF_t > \text{Critical Value}_{95\%}$, an explosive regime (bubble/liquidation cascade) is detected.
