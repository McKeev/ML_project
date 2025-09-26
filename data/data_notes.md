# DATA


## Introduction

This is the folder where we'll keep the data. Please make sure you document your approach. Please keep the raw data in the appropriate folder in case we might want to access it again.

**Cleaned Output:**
<br> Let's aim for EoW data (Friday) - closing. When naming cols in your outputs please make sure to name them something clear because we'll probably be dealing with a lot of vars (ex: not `vol`, but `spy_vol_1d`). Also, prefer underscores to spaces. Upload at higherst frequency but keep in mind we'll be frontfilling and keeping fridays. **==> It's your job to ensure this process dooesn't ruin your data**.


## Shopping List

Remove when we have it

### Rates & Yield
- Interest rates (short to long term, maybe SOFR 1y, 10y and 30y)
- Yield curve binary
- Fed Fund Futures
- Anticipated rate cuts

### Market & Momentum
- SPY PE
- Momentum index
- Market sentiment
- Maybe some 

### Key Economic Events
- Binary series of important events (FOMC announcements etc)
- NFP
- Inflation: CPI & PCE

### Consumer & Sentiment
- Consumer sentiment


## Obtained data with source

- **SPY -> 01-2003:** Refinitiv

- **Implied Correlations (3m) -> 01-2006:** Bloomberg

- **VIX -> 01-2003:** Bloomberg


## Features to build

- SPY stuff (backwards vol, lagged returns)

- GARCH(1, 1) prediction


## Special Features

- `Placeholder`: a feature that needs to be explained.
  
- VIX–Correlation Stress Interaction multiplies standardised VIX z-scores with standardised correl z-score. 
  This had a 126 day rolling window (vix_corr_interaction)
  Logic
  
1. When both VIX and correlation are unusually high (positive z-scores), their product is strongly positive, flagging a regime where fear and asset co-movement coincide—a hallmark of systemic stress.

2. When one is high but the other low, the product is muted or negative, indicating asymmetric stress (fear without contagion or contagion without elevated fear).

3. When both are low, the product is also positive but small, reflecting low-stress environments.

Interpretation
+Large positive peaks signal high joint stress—expect sharp volatility spikes in SPY soon.
+Deep negative troughs occur when one variable is high and the other is low—these can anticipate regime transitions (e.g., fear subsiding while correlations remain +elevated or vice versa).
+Values near zero imply normal conditions without synchronized fear and contagion.

**If we are not sure of using this, then we can use a blended interaction. The interaction feature uses VIX and correlation standardized over both a quarterly (≈63 trading-day) window and a semiannual (≈126 trading-day) window. Blend = Vix63*0.5 + Vix126*0.5 * Correl63*0.5 + Correl126*0.5.**

