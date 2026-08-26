# [B4-CH7] Nested Clustered Optimization (NCO)

## 1. Metadata
- **Book:** *Machine Learning for Asset Managers*
- **Author:** Marcos López de Prado
- **Year:** 2020 | **ISBN-13:** 978-1108792899
- **Domain:** Robust Portfolio Optimization, Markowitz Invariant, Clustering

---

## 2. Core Quantitative Formulations

### The NCO Algorithm
1. Denoise the empirical covariance matrix $\Sigma$ using Marcenko-Pastur.
2. Partition the $N$ assets into $K$ clusters $\{C_1, \dots, C_K\}$ via ONC / Hierarchical Clustering.
3. Compute **Intra-Cluster Optimal Weights** $w_k$ within each cluster $C_k$ (using Minimum Variance or Max Sharpe):
   $$w_k = \frac{\Sigma_{C_k}^{-1} \mathbf{1}}{\mathbf{1}^T \Sigma_{C_k}^{-1} \mathbf{1}}$$
4. Compute the **Reduced Cluster Covariance Matrix** $\hat{\Sigma} \in \mathbb{R}^{K \times K}$:
   $$\hat{\Sigma}_{i, j} = w_i^T \Sigma_{C_i, C_j} w_j$$
5. Compute **Inter-Cluster Optimal Weights** $\hat{w} \in \mathbb{R}^K$ across clusters:
   $$\hat{w} = \frac{\hat{\Sigma}^{-1} \mathbf{1}}{\mathbf{1}^T \hat{\Sigma}^{-1} \mathbf{1}}$$
6. Final asset weights: $W_i = w_{k, i} \cdot \hat{w}_k$ for asset $i \in C_k$.
