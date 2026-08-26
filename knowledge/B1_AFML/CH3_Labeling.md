# [B1-CH3] Labeling & Meta-Labeling

## 1. Metadata
- **Book:** *Advances in Financial Machine Learning*
- **Author:** Marcos López de Prado
- **Year:** 2018 | **ISBN-13:** 978-1119482086
- **Domain:** Supervised Labeling, Volatility Barriers, Meta-Modeling

---

## 2. Core Quantitative Thesis

Standard financial machine learning applications typically label price series using the **Fixed-Time Horizon Method**:
$$y_t = \text{sign}(p_{t + \Delta t} - p_t)$$
This method is fatally flawed for 3 reasons:
1. **Path Blindness:** It ignores what happens between $t$ and $t + \Delta t$. If the price drops 50% (triggering liquidation or stop loss) before recovering at $t + \Delta t$, the fixed-time method assigns a positive label even though the trader went bankrupt.
2. **Homoscedasticity Fallacy:** Fixed price thresholds or fixed time intervals ignore dynamic volatility $\sigma_t$. A 1% move in a low-volatility regime is highly significant, whereas a 1% move in a high-volatility cascade is pure noise.
3. **Low Information Content:** Most samples hover around $0$, resulting in noisy, uninformative labels.

### The Solution: The Triple-Barrier Method & Meta-Labeling
- **Triple-Barrier Method:** Sets dynamic profit-taking, stop-loss, and holding period expiration barriers dynamically scaled by real-time volatility $\sigma_t$.
- **Meta-Labeling:** Deconstructs the ML problem into two distinct models:
  - **Primary Model:** High-recall directional classifier or heuristic (predicts trade side $y^* \in \{-1, 1\}$).
  - **Secondary Model (Meta-Model):** High-precision classifier (predicts whether the primary model will hit profit-target before stop-loss: $y \in \{0, 1\}$).

---

## 3. Mathematical Formulations & Derivations

### A. Dynamic Volatility Estimation ($\sigma_t$)
Daily/bar volatility is computed using an Exponential Weighted Moving Average (EWMA) of log returns over a rolling span $T_{\text{span}}$:
$$\sigma_t = \text{EWMA}_{\text{span}}\left( \sqrt{\text{Var}\left( \ln\frac{p_t}{p_{t-\Delta t}} \right)} \right)$$

---

### B. The Triple-Barrier Method

For an event triggered at timestamp $t_0$, three barriers are initialized:
1. **Upper Horizontal Barrier (Profit Taking):**
   $$U(t) = p_{t_0} \cdot (1 + \text{pt} \cdot \sigma_{t_0})$$
2. **Lower Horizontal Barrier (Stop Loss):**
   $$L(t) = p_{t_0} \cdot (1 - \text{sl} \cdot \sigma_{t_0})$$
3. **Vertical Barrier (Holding Period Expiration):**
   $$t_1 = t_0 + \Delta t_{\text{max}}$$

**First-Touch Timestamp ($t^*$):**
$$t^* = \min \left\{ t \in [t_0, t_1] \mid p_t \ge U(t) \lor p_t \le L(t) \lor t = t_1 \right\}$$

---

### C. Standard Triple-Barrier Labeling (Without Meta-Labeling)
Given price return $r(t_0, t^*) = \frac{p_{t^*}}{p_{t_0}} - 1$:
$$y_{t_0} = \begin{cases} 
1 & \text{if upper barrier touched first} \\
-1 & \text{if lower barrier touched first} \\
0 \text{ or } \text{sign}(r(t_0, t^*)) & \text{if vertical barrier touched first}
\end{cases}$$

---

### D. Meta-Labeling Formulation (With Primary Model Side $s_{t_0} \in \{-1, 1\}$)

When a primary directional strategy suggests taking position $s_{t_0} \in \{-1, 1\}$:
- If $s_{t_0} = 1$ (Long):
  - Profit target is $U(t) = p_{t_0} (1 + \text{pt} \cdot \sigma_{t_0})$
  - Stop loss is $L(t) = p_{t_0} (1 - \text{sl} \cdot \sigma_{t_0})$
- If $s_{t_0} = -1$ (Short):
  - Profit target is $L(t) = p_{t_0} (1 - \text{pt} \cdot \sigma_{t_0})$
  - Stop loss is $U(t) = p_{t_0} (1 + \text{sl} \cdot \sigma_{t_0})$

**Binary Meta-Label ($y \in \{0, 1\}$):**
$$y_{t_0} = \begin{cases} 
1 & \text{if realized return matches side } s_{t_0} \text{ and hits profit barrier before stop loss} \\
0 & \text{otherwise (stopped out or timed out unprofitable)}
\end{cases}$$

---

## 4. Key Quantitative Advantages of Meta-Labeling

1. **Overcomes Quant Dilemma (Direction vs Sizing):** The primary model decides **when and where** to trade (high recall); the meta-model decides **whether and how much** to trade (high precision).
2. **Optimal Sizing via Output Probabilities:** The predicted probability $\hat{p} = P(y = 1 \mid X)$ directly parameterizes the **Kelly Criterion** or dynamic position size:
   $$\text{Size} = \text{sign}(s_{t_0}) \cdot \left( 2 \cdot \hat{p} - 1 \right)^+$$
3. **Mitigates Overfitting:** The secondary model filters false positives without having to learn complex directional market forecasting.

---

## 5. Formal Data Contract (I/O Specification)

### Input Data
- `close`: Price Series with DatetimeIndex
- `t_events`: DatetimeIndex of filtered sample points (e.g. from CUSUM filter)
- `pt_sl`: Tuple `(pt, sl)` of positive multipliers for profit-taking and stop-loss
- `target`: Series of rolling volatility $\sigma_t$ matching `t_events`
- `min_ret`: Minimum target return threshold to filter zero-volatility periods
- `num_days` or `vertical_barrier`: Max holding period duration $\Delta t_{\text{max}}$
- `side` (Optional): Series of primary model trade directions $\{-1, 1\}$

### Output Data Frame (`events_labeled`)
- `index`: Event start timestamp $t_0$
- `t1`: First touch timestamp $t^*$
- `trgt`: Target volatility threshold $\sigma_{t_0}$
- `side`: Primary model recommendation (1 or -1)
- `pt`: Realized upper horizontal barrier price
- `sl`: Realized lower horizontal barrier price
- `ret`: Realized return from $t_0$ to $t^*$
- `bin`: Binary label $y \in \{0, 1\}$ (Meta-label) or $\{-1, 0, 1\}$ (Standard label)

---

## 6. Target Codebase Modules
- `src/labeling/volatility.py`: Rolling EWMA volatility estimation.
- `src/labeling/triple_barrier.py`: Triple-barrier generator with vertical expiration and first-touch resolution.
- `src/labeling/meta_labeling.py`: Binary meta-label transformer and label pruning.
- `tests/test_b1_ch3_labeling.py`: Unit test verifying upper/lower touch precedence, vertical timeout, and meta-label side congruence.
