# [B1-CH6] Ensemble Methods in Finance

## 1. Metadata
- **Book:** *Advances in Financial Machine Learning*
- **Author:** Marcos López de Prado
- **Year:** 2018 | **ISBN-13:** 978-1119482086
- **Domain:** Ensembles, Bagging, Variance Reduction

---

## 2. Core Quantitative Thesis

In high signal-to-noise domains (image/NLP), **Boosting (AdaBoost, XGBoost)** is popular because it focuses on reducing bias by fitting hard residuals. 

In finance, however, **Boosting severely overfits to noise**. Financial returns have an extremely low signal-to-noise ratio; boosting forces base learners to memorize random noise spikes and outlier anomalies.

### The Solution: Bagging & Random Forests with Uniqueness Constraints
- **Bagging (Bootstrap Aggregation):** Primarily reduces **variance** without increasing bias.
- For $N$ independent classifiers with individual error rate $p < 0.5$, the ensemble error probability is the cumulative binomial distribution:
  $$P[X \le N/2] = \sum_{k=0}^{\lfloor N/2 \rfloor} \binom{N}{k} p^k (1 - p)^{N-k} \xrightarrow{N \to \infty} 0$$
- When observations are correlated (overlapping labels), standard bootstrapping oversamples duplicates. We must set `max_samples` equal to the **average uniqueness $\bar{u}$** or use **Sequential Bootstrapping** (from Chapter 4).

---

## 3. Mathematical Invariants & Anti-Patterns
1. **Bagging Over Boosting:** Prioritize Bagging / Random Forests / ExtraTrees over aggressive multi-depth gradient boosting when signal-to-noise ratio is low.
2. **Sub-Sampling Ratio Invariant:** Always set the bootstrap sample ratio $s \le \bar{u}$ where $\bar{u}$ is average uniqueness.
