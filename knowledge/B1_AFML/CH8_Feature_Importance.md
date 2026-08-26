# [B1-CH8] Feature Importance & Attribution

## 1. Metadata
- **Book:** *Advances in Financial Machine Learning*
- **Author:** Marcos López de Prado
- **Year:** 2018 | **ISBN-13:** 978-1119482086
- **Domain:** Feature Attribution, Substitution Effects, Collinearity Control

---

## 2. Core Quantitative Thesis

Standard feature importance methods (like Default Gini Importance in Scikit-Learn) suffer from 3 severe defects in financial applications:
1. **In-Sample Bias (MDI):** Mean Decrease Impurity evaluates feature splits inside training trees. It over-allocates importance to continuous noise features with high cardinality.
2. **Substitution Effects (Collinearity Masking):** When two features are correlated (e.g. 5-min OFI and 15-min OFI), tree algorithms arbitrarily split between them, making both appear half as important as they actually are.
3. **Overfitting to Noise:** Without out-of-sample cross-validation, spurious correlations appear as top predictors.

---

## 3. Mathematical Formulations & Algorithms

### A. Mean Decrease Accuracy (MDA) with Purged Cross-Validation
1. Train model on training set with purged CV.
2. Compute baseline out-of-sample performance $S_{\text{base}}$ (e.g. log-loss or cross-entropy) on purged test set.
3. For each feature $j \in \{1, \dots, F\}$:
   - Permute values of feature $j$ across test samples to destroy its correlation with the target: $\tilde{X}_{*, j}$.
   - Compute degraded test performance $S_{\text{perm}, j}$.
   - Compute importance: $I_j = S_{\text{base}} - S_{\text{perm}, j}$.
4. Standardize importance across folds: $z_j = \frac{\mu(I_j)}{\sigma(I_j) / \sqrt{K}}$.

### B. Single Feature Importance (SFI)
- Train and test a model on each feature $j$ in complete isolation using `PurgedKFold`.
- SFI is completely immune to substitution effects and multicollinearity.

### C. Clustered / Orthogonal Feature Importance
- Perform PCA / Hierarchical clustering on features to group collinear features into clusters $C_1, \dots, C_K$.
- Permute all features in cluster $C_k$ simultaneously to measure true collective information content.

---

## 4. Target Codebase Module
- `src/validation/feature_importance.py`: Purged MDA, SFI, and Clustered Feature Importance.
