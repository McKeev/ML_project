# DATA


## Introduction

This is the folder where we'll keep the data. Please make sure you document your approach. Please keep the raw data in the appropriate folder in case we might want to access it again.

**Cleaned Output:**
<br> Let's aim for EoW data (Friday) - closing. When naming cols in your outputs please make sure to name them something clear because we'll probably be dealing with a lot of vars (ex: not `vol`, but `spy_vol_1d`). Also, prefer underscores to spaces. Upload at higherst frequency but keep in mind we'll be frontfilling and keeping fridays. **==> It's your job to ensure this process dooesn't ruin your data**.


## Shopping List

Remove when we have it

### Rates & Yield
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

- **Overnight Rates -> 01-2000:** FRED

- **ICE BoFA High Yield Spreads -> 01-1997:** FRED

- **EMVMACROBUS (Monthly) -> 01-1985:** FRED


## Features to build

- Taylor Rule Series


## Special Features
  
- `VIX–Correlation Stress Interaction` multiplies standardised VIX z-scores with standardised correl z-score. This had a 126 day rolling window
  (vix_corr_interaction) and blended interaction Blend = Vix63*0.5 + Vix126*0.5 * Correl63*0.5 + Correl126*0.5.** (vix_corr_z_blend)

- `garch_interval`: conditional volaitility expected for next period. Interval indicates the interval of the returns used to fit. Fit on an expanding window => only uses information from past to observation

- `lchg_volume_spy`: log-change of the volume in the SPY (weekly).


  
