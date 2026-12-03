# Quantitative Methodology & Limitations of Ground Truth in Market Surveillance

## 1. The Ground Truth Dilemma in Cryptocurrency Surveillance
In financial anomaly detection and cryptocurrency market surveillance, **there is no perfect, universally verified public ground-truth dataset** for market manipulation.

CryptoGuard addresses this challenge using a multi-tiered provenance hierarchy:
- `VERIFIED`: Confirmed historical enforcement cases or forensic post-mortems (e.g., CFTC/SEC actions, public on-chain investigations).
- `WEAK_RULE`: Retrospective quantitative heuristic rules combining price run-ups, volume spikes, and subsequent sharp retracements.
- `SYNTHETIC`: Parametrically injected anomalies on top of real baseline market data for controlled benchmarking.

---

## 2. Weak-Label Evaluation Limitations

### A. Label Noise & False Positives
- **Legitimate Catalysts vs. Manipulation**: An unexpected fundamental catalyst (e.g., major exchange listing, technology breakthrough, ETF approval) exhibits sharp price appreciation and massive volume spikes that resemble pump dynamics. Weak rules may tag these legitimate events as positive.
- **Premature Reversals**: A high-volatility micro-cap token may experience random speculative volatility without coordinated collusion.

### B. False Negatives & Camouflaged Activity
- **Subtle Accumulation**: Sophisticated manipulation networks utilize algorithmic execution (TWAP/VWAP) to accumulate inventory over days or weeks before a rapid exit. Pure short-window runup heuristics will miss these multi-day campaigns.
- **Wash Trading & Layering**: Manipulation confined to order cancellations or wash trades without large price spikes will not be captured by price-runup heuristics alone.

### C. Retrospective Causality
- Weak labels look forward into $t + \Delta t$ to classify candle $t$. 
- **Strict Guardrail**: Future candles are strictly forbidden from entering feature calculations. Weak labels are evaluated after the fact and used for offline training of supervised baselines (XGBoost).

---

## 3. Synthetic Benchmark Limitations
While parametric event injection enables controlled sensitivity and recall testing:
- **Simplified Microstructure**: Geometric Brownian motion with injected drift does not fully simulate dynamic limit-order book queue depletion, cancellation cascades, or cross-venue liquidity arbitrage.
- **Provenance Discipline**: All synthetic samples carry explicit metadata (`label_provenance = "synthetic"`). Metric reports must always report performance separately on synthetic vs. historical data.

---

## 4. Why Chronological Embargo Buffers are Mandatory

In rolling feature engineering, feature vectors computed at timestamp $t$ incorporate information from $[t - W, t]$.
If a dataset is partitioned without a gap:
- The first validation sample at index $t_{\text{val}}$ incorporates observations from $[t_{\text{val}} - 60, t_{\text{val}}]$, which directly overlap with the end of the training set.
- This creates **information leakage through autocorrelation and rolling window overlap**, artificially inflating validation scores.
- CryptoGuard enforces a strict **embargo buffer** of length $W_{\text{embargo}} = \max(\text{window}) + \text{sequence\_length} = 90$ minutes between all contiguous partitions.
