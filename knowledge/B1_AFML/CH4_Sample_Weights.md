# [B1-CH4] Sample Weights & Sequential Bootstrapping

## 1. Metadata
- **Book:** *Advances in Financial Machine Learning*
- **Author:** Marcos López de Prado
- **Year:** 2018 | **ISBN-13:** 978-1119482086
- **Domain:** Sample Weighting, Non-IID Concurrency, Bootstrapping

---

## 2. Core Quantitative Thesis

Labels derived from financial time series (such as triple-barrier labels) have overlapping lifespans $[t_{i, 0}, t_{i, 1}]$. When two labels overlap:
1. **Violation of IID Assumptions:** The labels share the exact same underlying price returns during the overlapping period, inducing severe auto-correlation and multi-collinearity.
2. **Standard Bagging / Random Forests Fail:** Standard bootstrapping draws samples with replacement uniformly at random, which samples redundant overlapping labels repeatedly and leads to severe overfit ensembles.
3. **Unequal Information Content:** A label spanning a high-volatility event where price moved 10% carries much more informational value than a label spanning a flat consolidation period.

### The Solution:
- **Average Uniqueness ($\bar{u}_i$):** Weighting samples inversely to their concurrency $c_t$.
- **Sequential Bootstrapping:** Iteratively sampling observations with probability proportional to their marginal uniqueness given the already drawn sample set.
- **Return Attribution Weighting ($w_i$):** Scaling sample weights by the sum of absolute returns divided by concurrent event counts.
- **Time-Decay Weighting:** Adjusting older historical samples with a smooth decay function based on cumulative uniqueness.

---

## 3. Mathematical Formulations & Derivations

### A. Concurrency & Average Uniqueness
Let $I$ be the number of events. Let $1_{t \in [t_{i, 0}, t_{i, 1}]}$ be an indicator of whether event $i$ is active at bar timestamp $t$.

1. **Number of Concurrent Events at time $t$:**
   $$c_t = \sum_{i=1}^I 1_{t \in [t_{i, 0}, t_{i, 1}]}$$
2. **Uniqueness of Label $i$ at time $t$:**
   $$u_{i, t} = \frac{1_{t \in [t_{i, 0}, t_{i, 1}]}}{c_t}$$
3. **Average Uniqueness of Label $i$ over its lifespan:**
   $$\bar{u}_i = \frac{\sum_{t=t_{i, 0}}^{t_{i, 1}} u_{i, t}}{\sum_{t=t_{i, 0}}^{t_{i, 1}} 1_{t \in [t_{i, 0}, t_{i, 1}]}}$$

---

### B. Sequential Bootstrap Algorithm
Standard bootstrap draws uniformly with replacement with expected uniqueness $\approx 1 - e^{-1} \approx 0.632$ on independent data, but drops below $0.10$ on overlapping financial data.

**Algorithm:**
1. Initialize drawn set $\phi = \emptyset$.
2. For iteration $k = 1, \dots, N$:
   - For each candidate observation $i \in \{1, \dots, I\}$, compute the potential average uniqueness of the combined set:
     $$\bar{u}_{i \mid \phi} = \text{AvgUniqueness}(\phi \cup \{i\})$$
   - Define probability distribution $P(i) = \frac{\bar{u}_{i \mid \phi}}{\sum_j \bar{u}_{j \mid \phi}}$.
   - Draw observation $i^*$ according to $P(i)$ and append to $\phi$: $\phi \leftarrow \phi \cup \{i^*\}$.
3. Return sample index set $\phi$.

---

### C. Sample Weight by Absolute Return Attribution
Let $r_t = \ln(p_t) - \ln(p_{t-1})$ be the continuous log return at bar $t$.

The sample weight $w_i$ attributes the absolute returns generated during the event lifespan, scaled inversely by the number of concurrent events active at each step:
$$\tilde{w}_i = \sum_{t=t_{i, 0}}^{t_{i, 1}} \frac{|r_t|}{c_t}$$
Normalize weights so that their sum equals the total number of observations $I$:
$$w_i = \tilde{w}_i \cdot \frac{I}{\sum_{j=1}^I \tilde{w}_j}$$

---

### D. Time Decay of Sample Weights
To account for structural market regime shifts, we apply a linear or exponential time-decay function to sample uniqueness:
Let $C_t = \sum_{\tau=1}^t \bar{u}_\tau$ be the cumulative uniqueness up to event $t$, and $C_I$ the total uniqueness.
For decay parameter $c \in [0, 1]$ (where $c=1$ is no decay, $c=0$ is maximum decay):
$$a_t = \max\left(0, a + b \cdot C_t\right)$$
where $b = \frac{1 - c}{C_I}$ and $a = 1 - b \cdot C_I = c$.

---

## 4. Formal Data Contract (I/O Specification)

### Input Data
- `t1`: pd.Series mapping event start timestamp $t_0$ to end timestamp $t_1$
- `num_co_events` or `close`: Price series to compute concurrency and return attribution
- `clf_last_w`: Float $c \in [0, 1]$ controlling time-decay slope

### Output
- `weights`: pd.Series of normalized float weights for each event $t_0$

---

## 5. Target Codebase Modules
- `src/models/weights.py`: Event concurrency, average uniqueness, return attribution, and time-decay factor calculation.
- `src/models/bootstrap.py`: Sequential bootstrap sampler.
