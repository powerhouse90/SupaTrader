# [B2-CH5_8] Limit Order Queue Dynamics & The Santa Fe Model

## 1. Metadata
- **Book:** *Trades, Quotes and Prices*
- **Authors:** Jean-Philippe Bouchaud et al.
- **Year:** 2018 | **ISBN-13:** 978-1107164994
- **Domain:** Queue Depletion, First-Passage Times, Santa Fe Model

---

## 2. Core Quantitative Formulations

### A. Single-Queue Depletion & Cancellation Rates
Let $q(t)$ be the queue size at the best bid.
- Limit order placement rate: $\lambda$
- Market order consumption rate: $\mu$
- Cancellation rate: $\nu(q) = \nu_0 \cdot q$

The expected time to queue depletion $T_{\text{deplete}}(q_0)$ for initial queue size $q_0$:
$$T_{\text{deplete}}(q_0) \approx \frac{1}{\nu_0} \ln\left( 1 + \frac{\nu_0 q_0}{\mu} \right)$$

### B. Santa Fe Zero-Intelligence Equilibrium Spread (Ch 8)
In a zero-intelligence limit order book with limit placement rate $\alpha$, market order rate $\mu$, and cancellation rate $\delta$:
$$S_{\text{SF}} \approx \frac{\mu}{\alpha} \ln\left( 1 + \frac{\alpha}{\delta} \right)$$
