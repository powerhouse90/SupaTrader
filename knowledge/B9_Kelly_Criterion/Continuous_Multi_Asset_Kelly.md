# [B9] The Kelly Capital Growth Criterion & Drawdown-Constrained Sizing

## 1. Metadata
- **Book:** *The Kelly Capital Growth Investment Criterion: Theory and Practice*
- **Authors:** Leonard C. MacLean, Edward O. Thorp, William T. Ziemba
- **Year:** 2011 | **ISBN-13:** 978-9814293495
- **Domain:** Capital Growth, Optimal Leverage, Risk of Ruin

---

## 2. Core Quantitative Formulations

### A. Continuous Multi-Asset Kelly Sizing
Given expected excess returns vector $\mu - r$ and covariance matrix $\Sigma$:
$$f^* = \Sigma^{-1} (\mu - r)$$

### B. Fractional Kelly & Drawdown Control
Full Kelly ($f = 1.0$) maximizes asymptotic log wealth growth, but exhibits massive drawdowns (80%+ drawdowns occur with probability 1 over long horizons).
Using **Half-Kelly ($f = 0.5$)**:
- Preserves **75% of maximum growth rate**.
- Reduces portfolio variance by **75%**.
- Slashes risk of severe drawdown to nearly zero.

**Fractional Sizing with Maximum Drawdown Constraint ($D_{\text{max}}$):**
$$f_{\text{safe}} = \min\left( f^*, \frac{2 \cdot \ln(1 / (1 - D_{\text{max}}))}{\text{Sharpe}^2} \right)$$
