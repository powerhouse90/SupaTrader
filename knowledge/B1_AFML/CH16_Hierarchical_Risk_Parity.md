# [B1-CH16] Hierarchical Risk Parity (HRP)

## 1. Metadata
- **Book:** *Advances in Financial Machine Learning*
- **Author:** Marcos López de Prado
- **Year:** 2018 | **ISBN-13:** 978-1119482086
- **Domain:** Portfolio Allocation, Machine Learning Clustering, Robust Risk Parity

---

## 2. Core Quantitative Thesis

Markowitz Mean-Variance Optimization (Critical Line Algorithm / CLA) requires inverting the covariance matrix $\Sigma^{-1}$. When assets are correlated, $\Sigma$ has a massive **condition number**, amplifying noise and producing wildly erratic, unstable portfolio weights.

### The Solution: Hierarchical Risk Parity (HRP)
HRP uses unsupervised machine learning (hierarchical tree clustering) to build a robust risk parity allocation without inverting covariance matrices:
1. **Tree Clustering:** Converts correlation matrix into a distance metric $d_{i, j} = \sqrt{\frac{1}{2}(1 - \rho_{i, j})}$ and clusters assets.
2. **Quasi-Diagonalization:** Reorders covariance rows/columns so similar assets are adjacent.
3. **Recursive Bisection:** Allocates risk top-down between sub-clusters based on cluster variance.

---

## 3. Mathematical Formulations & Algorithms

### A. Distance Metric
$$d_{i, j} = \sqrt{\frac{1}{2} (1 - \rho_{i, j})}$$

### B. Cluster Variance & Top-Down Weight Allocation
For two split sub-clusters $C_1$ and $C_2$ with asset covariance blocks $V_1, V_2$:
The cluster variance $v_k$ is:
$$w_k = \frac{\text{diag}(V_k)^{-1}}{\mathbf{1}^T \text{diag}(V_k)^{-1} \mathbf{1}}$$
$$v_k = w_k^T V_k w_k$$

The allocation factor $\alpha \in [0, 1]$ between cluster $C_1$ and $C_2$ is:
$$\alpha = 1 - \frac{v_1}{v_1 + v_2} = \frac{v_2}{v_1 + v_2}$$
Weights are updated recursively:
$$w_{C_1} = w_{C_1} \cdot \alpha, \quad w_{C_2} = w_{C_2} \cdot (1 - \alpha)$$

---

## 4. Target Codebase Module
- `src/risk/hrp.py`: Complete HRP portfolio optimizer.
