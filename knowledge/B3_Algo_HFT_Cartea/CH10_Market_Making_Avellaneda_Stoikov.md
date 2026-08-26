# [B3-CH10] High-Frequency Market Making (Avellaneda-Stoikov Framework)

## 1. Metadata
- **Book:** *Algorithmic and High-Frequency Trading*
- **Authors:** Álvaro Cartea, Sebastian Jaimungal, José Penalva
- **Year:** 2015 | **ISBN-13:** 978-1107091146
- **Domain:** Market Making, Limit Order Placement, Inventory Skewing

---

## 2. Core Quantitative Formulations

### A. Reservation (Indifference) Price
A market maker holding inventory $q$ with risk aversion $\gamma$ and asset volatility $\sigma$ has a reservation price $r(s, q, t)$ lower than mid-price $s$ when long ($q > 0$) and higher when short ($q < 0$):
$$r(s, q, t) = s - q \cdot \gamma \sigma^2 (T - t)$$

---

### B. Optimal Bid & Ask Spreads from Mid-Price
Let limit order arrival intensity at distance $\delta$ be $\lambda(\delta) = A e^{-k \delta}$.
The optimal half-spreads placed on the limit order book are:
$$\delta^b(q, t) = \frac{1}{\gamma} \ln\left(1 + \frac{\gamma}{k}\right) + \frac{2q + 1}{2} \gamma \sigma^2 (T - t)$$
$$\delta^a(q, t) = \frac{1}{\gamma} \ln\left(1 + \frac{\gamma}{k}\right) - \frac{2q - 1}{2} \gamma \sigma^2 (T - t)$$

**Total Optimal Spread:**
$$S^*(t) = \delta^b + \delta^a = \frac{2}{\gamma} \ln\left(1 + \frac{\gamma}{k}\right) + \gamma \sigma^2 (T - t)$$

**Optimal Limit Prices to Post:**
- Bid Price: $p_{\text{bid}} = s - \delta^b(q, t)$
- Ask Price: $p_{\text{ask}} = s + \delta^a(q, t)$

When long ($q > 0$), the bid price drops further and ask price moves closer to mid to encourage inventory offloading.
