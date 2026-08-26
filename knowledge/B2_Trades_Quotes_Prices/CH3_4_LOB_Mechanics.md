# [B2-CH3_4] Limit Order Book Mechanics, Depth Skew & Micro-Price

## 1. Metadata
- **Book:** *Trades, Quotes and Prices: Financial Markets Under the Microscope*
- **Authors:** Jean-Philippe Bouchaud, Julius Bonart, Jonathan Donier, Martin Gould
- **Year:** 2018 | **ISBN-13:** 978-1107164994
- **Domain:** Order Book Mechanics, Depth Profiles, Micro-Price

---

## 2. Core Quantitative Formulations

### A. Level-1 Depth Imbalance & Spread
Let $p_t^b, v_t^b$ be the best bid price and size, and $p_t^a, v_t^a$ be the best ask price and size.
1. **Bid-Ask Spread:** $S_t = p_t^a - p_t^b$
2. **Mid-Price:** $M_t = \frac{p_t^a + p_t^b}{2}$
3. **Book Imbalance (Skew):**
   $$I_t = \frac{v_t^b - v_t^a}{v_t^b + v_t^a} \in [-1, 1]$$

### B. Micro-Price (Volume-Weighted Mid-Price)
The micro-price adjusts the mid-price based on immediate queue depletion probability:
$$P_{\text{micro}, t} = \frac{v_t^b \cdot p_t^a + v_t^a \cdot p_t^b}{v_t^b + v_t^a} = p_t^b + \left(\frac{v_t^b}{v_t^b + v_t^a}\right) \cdot (p_t^a - p_t^b)$$
The micro-price drift $\Delta P_{\text{micro}, t} = P_{\text{micro}, t} - M_t$ provides an instantaneous sub-millisecond directional forecast.

### C. Multi-Level Cumulative Depth Skew
Across top $K$ levels of the order book:
$$I_t^{(K)} = \frac{\sum_{k=1}^K v_{k, t}^b - \sum_{k=1}^K v_{k, t}^a}{\sum_{k=1}^K v_{k, t}^b + \sum_{k=1}^K v_{k, t}^a}$$
