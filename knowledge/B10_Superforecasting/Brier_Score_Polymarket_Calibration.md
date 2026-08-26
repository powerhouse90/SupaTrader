# [B10] Superforecasting, Brier Score Calibration & Polymarket CLOB

## 1. Metadata
- **Book:** *Superforecasting: The Art and Science of Prediction*
- **Authors:** Philip E. Tetlock, Dan Gardner
- **Year:** 2015 | **ISBN-13:** 978-0804136693
- **Domain:** Probability Calibration, Brier Scoring, Binary Prediction Markets

---

## 2. Core Quantitative Formulations

### A. The Brier Score (Strictly Proper Scoring Rule)
For $N$ binary events where $f_t \in [0, 1]$ is predicted probability and $o_t \in \{0, 1\}$ is realized outcome:
$$BS = \frac{1}{N} \sum_{t=1}^N (f_t - o_t)^2 \in [0, 1]$$
- $BS = 0$: Perfect foresight.
- $BS = 0.25$: Random 50/50 guessing baseline.

### B. Murphy's Brier Score Decomposition
$$BS = \text{Reliability} - \text{Resolution} + \text{Uncertainty}$$
1. **Reliability (Calibration Error):** Measures whether events predicted with probability $p$ actually occur with empirical frequency $p$.
2. **Resolution (Discriminative Power):** Measures how far predicted probabilities deviate from the base rate $\bar{o}$.
3. **Uncertainty:** Base market variance $\bar{o}(1 - \bar{o})$.

### C. Platt Scaling (Logistic Probability Calibration)
Calibrating raw model logits $z_t$ into true probabilities:
$$P(y_t = 1 \mid z_t) = \frac{1}{1 + \exp(A z_t + B)}$$
fitted via maximum likelihood log-loss on validation sets.
