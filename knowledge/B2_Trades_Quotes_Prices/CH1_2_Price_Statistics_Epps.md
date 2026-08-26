# [B2-CH1_2] Price Statistics, Volatility Signature Plots & Heavy Tails

## 1. Metadata
- **Book:** *Trades, Quotes and Prices: Financial Markets Under the Microscope*
- **Authors:** Jean-Philippe Bouchaud, Julius Bonart, Jonathan Donier, Martin Gould
- **Year:** 2018 | **ISBN-13:** 978-1107164994
- **Domain:** Microstructure Noise, Epps Effect, Volatility Signature Plots

---

## 2. Core Quantitative Formulations

### A. Volatility Signature Plot
Given a price series sampled at lag $\tau$, the annualized realized variance $V(\tau)$ is:
$$V(\tau) = \frac{1}{\tau} \mathbb{E}\left[ (P_{t+\tau} - P_t)^2 \right] = \sigma_0^2 \left( 1 + 2 \sum_{\ell=1}^\infty C_r(\ell) \right)$$
where $C_r(\ell)$ is return autocorrelation at lag $\ell$.
- At ultra-short horizons ($\tau \to 0$), $V(\tau)$ spikes due to **bid-ask bounce** (negative autocorrelation in tick returns).
- In multi-asset cross-correlations, correlation $\rho_{i, j}(\tau)$ drops to 0 as $\tau \to 0$ due to asynchronous trading (**The Epps Effect**).

### B. The Cubic Law of Returns & Tail Exponent
The distribution of large price returns decays as a power law:
$$P(|r| > x) \propto x^{-\zeta}, \quad \zeta \approx 3 \pm 0.2$$
