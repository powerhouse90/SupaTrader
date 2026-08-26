# [B1-CH14] Backtest Statistics, PSR & Deflated Sharpe Ratio (DSR)

## 1. Metadata
- **Book:** *Advances in Financial Machine Learning*
- **Author:** Marcos López de Prado
- **Year:** 2018 | **ISBN-13:** 978-1119482086
- **Domain:** Performance Diagnostics, Multiple Testing Correction, Overfitting Defense

---

## 2. Core Quantitative Thesis

Standard Sharpe Ratios reported in finance are deeply misleading for two reasons:
1. **Non-Normality of Returns:** Returns have negative skewness ($\gamma_3$) and fat kurtosis ($\gamma_4$), drastically inflating standard Sharpe estimates.
2. **Selection Bias & Multiple Testing (Data Mining):** When a researcher or AI agent tests $N$ variations of a strategy, the maximum Sharpe ratio $\max_n \{SR_n\}$ will look phenomenal purely by random chance.

### The Solution: Probabilistic Sharpe Ratio (PSR) & Deflated Sharpe Ratio (DSR)
- **PSR:** Calculates the probability that the estimated Sharpe Ratio is truly greater than a benchmark $SR^*$ after adjusting for skewness and kurtosis.
- **DSR:** Calculates the probability that the best Sharpe Ratio among $N$ historical trials is statistically genuine after adjusting for the variance of trials $\text{Var}[SR_n]$, track record length $T$, skewness, and kurtosis.

---

## 3. Mathematical Formulations

### A. Probabilistic Sharpe Ratio (PSR)
$$PSR(SR^*) = \Phi\left( \frac{(SR - SR^*) \sqrt{T - 1}}{\sqrt{1 - \gamma_3 SR + \frac{\gamma_4 - 1}{4} SR^2}} \right)$$
where $\Phi$ is the standard Normal CDF, $\gamma_3$ is return skewness, and $\gamma_4$ is return kurtosis.

---

### B. Deflated Sharpe Ratio (DSR)
Given $N$ independent trials with variance $V = \text{Var}[SR_n]$, the expected maximum Sharpe ratio under the null hypothesis (zero true alpha) is:
$$SR_0 = \sqrt{V} \cdot \left[ (1 - \gamma) \Phi^{-1}\left(1 - \frac{1}{N}\right) + \gamma \Phi^{-1}\left(1 - \frac{1}{N e}\right) \right]$$
where $\gamma \approx 0.5772156649$ (Euler-Mascheroni constant).

The **Deflated Sharpe Ratio** is then:
$$DSR = PSR(SR_0)$$
Any strategy backtest with $DSR < 0.95$ must be rejected as a false positive.

---

### C. Return Concentration: Herfindahl-Hirschman Index (HHI)
Measures whether returns were generated consistently or concentrated in a few outlier bets:
$$HHI = \frac{\sum_{i=1}^k r_i^2}{\left( \sum_{i=1}^k |r_i| \right)^2} \in [0, 1]$$
A low HHI ($\approx 0$) indicates uniform alpha generation; high HHI indicates lucky tail events.

---

## 4. Target Codebase Module
- `src/validation/backtest_stats.py`: PSR, DSR, HHI concentration, and drawdown duration analytics.
