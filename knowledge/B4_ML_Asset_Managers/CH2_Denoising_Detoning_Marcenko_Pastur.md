# [B4-CH2] Marcenko-Pastur Denoising & Detoning of Covariance Matrices

## 1. Metadata
- **Book:** *Machine Learning for Asset Managers*
- **Author:** Marcos López de Prado
- **Year:** 2020 | **ISBN-13:** 978-1108792899
- **Domain:** Random Matrix Theory, Covariance Denoising, Detoning

---

## 2. Core Quantitative Formulations

### A. The Marcenko-Pastur Theorem
For a matrix $X \in \mathbb{R}^{T \times N}$ of IID random variables with variance $\sigma^2$, as $T, N \to \infty$ with $q = T/N \ge 1$, the empirical eigenvalue distribution of $C = \frac{1}{T} X^T X$ converges to the Marcenko-Pastur density:
$$f(\lambda) = \begin{cases} 
\frac{q}{2\pi \sigma^2 \lambda} \sqrt{(\lambda_+ - \lambda)(\lambda - \lambda_-)} & \text{if } \lambda \in [\lambda_-, \lambda_+] \\
0 & \text{otherwise}
\end{cases}$$
where the theoretical noise bounds are:
$$\lambda_\pm = \sigma^2 \left( 1 \pm \sqrt{\frac{1}{q}} \right)^2$$
Any eigenvalue $\lambda_i > \lambda_+$ represents **genuine market signal / structural factors**. Eigenvalues $\lambda_i \le \lambda_+$ represent **pure noise**.

---

### B. Constant Residual Eigenvalue Denoising
1. Perform spectral decomposition $C = V \Lambda V^T$ with $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_N$.
2. Identify signal eigenvalues $\lambda_1, \dots, \lambda_k > \lambda_+$.
3. Replace all noise eigenvalues $j > k$ with their mean:
   $$\bar{\lambda} = \frac{1}{N - k} \sum_{j=k+1}^N \lambda_j$$
   $$\tilde{\Lambda} = \text{diag}(\lambda_1, \dots, \lambda_k, \bar{\lambda}, \dots, \bar{\lambda})$$
4. Reconstruct correlation matrix and rescale diagonal to 1:
   $$\tilde{C} = V \tilde{\Lambda} V^T$$
   $$C_{\text{denoised}} = \tilde{C} \oslash (\sqrt{\text{diag}(\tilde{C})} \otimes \sqrt{\text{diag}(\tilde{C})}^T)$$

---

### C. Market Detoning
The largest eigenvector $v_1$ typically represents the collective market mode ($\beta_{\text{market}}$).
To isolate pure idiosyncratic alpha correlations, we subtract the market mode:
$$C_{\text{detoned}} = C_{\text{denoised}} - v_1 \lambda_1 v_1^T$$
and rescale diagonal to 1.
