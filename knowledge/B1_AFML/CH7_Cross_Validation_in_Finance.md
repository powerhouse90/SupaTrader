# [B1-CH7] Cross-Validation in Finance & CPCV

## 1. Metadata
- **Book:** *Advances in Financial Machine Learning*
- **Author:** Marcos López de Prado
- **Year:** 2018 | **ISBN-13:** 978-1119482086
- **Domain:** Cross-Validation, Combinatorial Purging, Overfitting Control

---

## 2. Core Quantitative Thesis

Standard K-Fold Cross-Validation assumes observations are drawn IID. In finance:
1. **Information Leakage via Overlapping Labels:** If a training label evaluation window $[t_{0, \text{train}}, t_{1, \text{train}}]$ overlaps with a test sample $[t_{0, \text{test}}, t_{1, \text{test}}]$, the model is tested on information it has already seen, producing grossly inflated Sharpe ratios.
2. **Post-Test Auto-Correlation Leakage:** Even after the test set ends, auto-correlated feature states (like moving averages or volatility regimes) carry test set information into immediately subsequent training bars.

### The Solution: Purged K-Fold & Combinatorial Purged Cross-Validation (CPCV)
1. **Purging:** Removing all training labels $i$ whose lifespan $[t_{0, i}, t_{1, i}]$ overlaps with any test label $[t_{0, j}, t_{1, j}]$.
2. **Embargoing:** Removing training labels that occur immediately after the test set for an embargo duration $h \approx \alpha \cdot \text{bar\_span}$.
3. **Combinatorial Purged Cross-Validation (CPCV):** Splitting $T$ bars into $N$ groups, testing on all $\binom{N}{k}$ combinations of $k$ test groups. This produces $\binom{N}{k}$ unique out-of-sample backtest paths, allowing us to evaluate the full probability distribution of performance metrics (Sharpe ratio, max drawdown) rather than a single overfit historical path.

---

## 3. Mathematical Formulations & Derivations

### A. Purging Condition
Given test set time interval $[t_{0, \text{test}}, t_{1, \text{test}}]$, a training observation $i$ with start $t_{0, i}$ and label end $t_{1, i}$ must be purged if:
$$\left( t_{0, \text{test}} \le t_{1, i} \right) \land \left( t_{0, i} \le t_{1, \text{test}} \right)$$

### B. Embargo Condition
Let $t_{\text{test, end}} = \max(t_{1, \text{test}})$. For an embargo fraction $h \in [0.01, 0.05]$ of total samples:
$$\text{Embargo End} = t_{\text{test, end}} + \Delta t_{\text{embargo}}$$
Any training sample starting in $[t_{\text{test, end}}, \text{Embargo End}]$ is dropped.

---

## 4. Target Codebase Module
- `src/validation/cross_validation.py`: `PurgedKFold` and `CombinatorialPurgedKFold` cross-validators compatible with scikit-learn.
