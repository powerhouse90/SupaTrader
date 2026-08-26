# [B1-CH18] Information-Theoretic Entropy Features

## 1. Metadata
- **Book:** *Advances in Financial Machine Learning*
- **Author:** Marcos López de Prado
- **Year:** 2018 | **ISBN-13:** 978-1119482086
- **Domain:** Entropy, Information Theory, Order Flow Compressibility

---

## 2. Core Quantitative Formulations

### A. Shannon Plug-in Entropy
For a discrete sequence of symbols (e.g. tick signs $\{-1, 1\}$ or return bins):
$$H(X) = -\sum_{i=1}^k p_i \log_2(p_i)$$

### B. Kontoyiannis / Lempel-Ziv (LZ) Entropy Estimator
Measures the rate at which new information / patterns appear in a sequential bitstream:
$$\hat{H}_{LZ} = \frac{n \ln(2)}{\sum_{i=1}^n L_i}$$
where $L_i$ is the length of the shortest prefix of the stream starting at index $i$ that was not observed previously in the window $[1, i-1]$.
- **Low Entropy ($\hat{H} \ll 1$):** High structure, repetitive order flow, informed trading (strong signal).
- **High Entropy ($\hat{H} \approx 1$):** Complete randomness, efficient noise.
