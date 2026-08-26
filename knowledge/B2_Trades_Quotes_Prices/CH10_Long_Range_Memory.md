# [B2-CH10] Long-Range Persistence of Order Flow

## 1. Metadata
- **Book:** *Trades, Quotes and Prices*
- **Authors:** Jean-Philippe Bouchaud et al.
- **Year:** 2018 | **ISBN-13:** 978-1107164994
- **Domain:** Order Flow Autocorrelation, Metaorder Splitting, Fractional Memory

---

## 2. Core Quantitative Formulations

### Power-Law Order Sign Autocorrelation
Trade signs $\epsilon_t \in \{-1, 1\}$ (buy vs sell initiated) exhibit long memory decaying as a power law:
$$C(\ell) = \mathbb{E}[\epsilon_t \epsilon_{t+\ell}] \approx c_0 \cdot \ell^{-\gamma}, \quad 0 < \gamma < 1 \text{ (empirically } \gamma \approx 0.5\text{)}$$
Because $\sum_{\ell=1}^\infty C(\ell) = \infty$, raw order flow is mathematically **non-integrable (long-range persistent)**.
