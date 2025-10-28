# Hidden Markov Model (HMM) Regime Detection

A sophisticated regime detection system using Hidden Markov Models to identify market regimes and generate adaptive volatility targets for portfolio management.

**DISCLAIMER:** Heavy AI usage to generate this document. This being said, I've read through it and it seems consistent.

## Overview

This implementation uses Gaussian Hidden Markov Models to:
1. Discover latent market regimes from historical features
2. Predict future regimes using walk-forward analysis
3. Generate adaptive volatility targets based on regime predictions
4. Maintain strict no-look-ahead bias throughout the prediction process

## Quick Start

```python
from src.HMM.model import HMMRegimePredictor, rolling_window_predict
from src.HMM.features import features_df
from src.vol import backtest_target

# Load features
features = features_df(['SLOPE_2Y_10Y', 'LRET', 'RealVol', 'DIST_MA3m'])

# Initialize and fit model
model = HMMRegimePredictor(n_regimes=3)
model.prepare_data(features).fit()

# Generate volatility targets
vol_results = model.get_vol_targets(base_vol_target=10)

# Backtest
comp = backtest_target(vol_results['Vol_Target'])
print(comp.performance_table())
```

## HMMRegimePredictor Class

### Initialization

```python
model = HMMRegimePredictor(
    n_regimes=3,              # Number of market regimes
    covariance_type='full',   # 'full', 'diag', 'spherical', or 'tied'
    logger_level='INFO'       # Logging verbosity
)
```

### Key Methods

#### 1. prepare_data(df, test_start_date)
Splits data into train/test sets maintaining temporal order.

```python
model.prepare_data(features_df, test_start_date='2008-01-01')
```

#### 2. fit(n_iter=100, random_restarts=5)
Fits HMM on training data using EM algorithm.

```python
model.fit(n_iter=100, random_restarts=5)
```

#### 3. get_vol_targets(base_vol_target=10, ...)
Generates volatility targets based on regime predictions.

```python
vol_results = model.get_vol_targets(
    base_vol_target=10,
    regime_multipliers=None,  # Auto-rank by Sharpe ratio
    multiplier_range=[0.5, 1.5],
    rank_by='calc_sharpe'
)
```

**Returns DataFrame with:**
- `Regime_Prediction`: Predicted regime (int)
- `Prob_Regime_{i}`: Probability of each regime
- `Vol_Target_Multiplier`: Probability-weighted multiplier
- `Vol_Target`: Final volatility target
- `Signal`: Risk signal (RISK_OFF/NEUTRAL/RISK_ON)

### Rolling Window Predictions

For more robust predictions with periodic refitting:

```python
from src.HMM.model import rolling_window_predict

model = HMMRegimePredictor(n_regimes=3, logger_level='WARNING')
results = rolling_window_predict(
    model,
    features,
    window_size=260,      # 5 years of weekly data
    refit_quarters=1,     # Refit quarterly
    base_vol_target=10
)
```

## Available Features


### Volatility


#### `VIX` - Volatility Index

VIX measures market expectation of near term volatility conveyed by stock index option prices. 
Often referred to as the "Fear Index", this feature measures market sentiment.


### Macro


#### `SLOPE_2Y_10Y` - 10-Year Minus 2-Year Treasury Yield Spread (FRED)

The 10-Year–2-Year Treasury Yield Spread measures the difference between the yield on the U.S. 10-year Treasury note and the 2-year Treasury note.
It reflects investors’ expectations for future growth, inflation, and monetary policy.

A **positive** slope (long yields > short yields) typically signals expectations of sustained economic expansion and normal monetary conditions.

An **inverted** slope (short yields > long yields) often precedes economic slowdowns or recessions, as markets anticipate rate cuts.

#### `MACROBUS` - Equity Market Volatility Tracker: Macroeconomic News and Outlook: Business Investment And Sentiment [(FRED)](https://fred.stlouisfed.org/series/EMVMACROBUS)

Measures the share of newspaper articles that discuss E: economic, economy, financial ; M: stock market, equity, S&P ; V: volatility, risky or uncertainty in the context of macroeconomic and business conditions.
It is derived from large-scale text analysis of major newspapers (e.g., Wall Street Journal, Financial Times, New York Times), identifying articles that simultaneously mention terms related to the economy and uncertainty.

The index reflects the intensity of media coverage of macroeconomic uncertainty — capturing shifts in the perceived stability of the economic and business environment.
It typically rises during recessions, crises, and major policy changes, and declines during stable periods of growth.


### Credit


#### `HY_SPREAD` - ICE BofA US High Yield Index Option-Adjusted Spread [(FRED)](https://fred.stlouisfed.org/series/BAMLH0A0HYM2)

The ICE BofA Option-Adjusted Spreads (OASs) are the calculated spreads between a computed OAS index of all bonds in a given rating category and a spot Treasury curve.
An OAS index is constructed using each constituent bond's OAS, weighted by market capitalization.
The ICE BofA High Yield Master II OAS uses an index of bonds that are below investment grade (those rated BB or below).

This feature helps with regime classification by providing a measure of willingness to take risk.


### SPY


#### `LRET` - Weekly log-return of SPY (Refinitiv)

Measures the continuously compounded rate of change in the SPDR S&P 500 ETF Trust (SPY) price from one week to the next.
It is calculated as the natural logarithm of the ratio of consecutive weekly closing prices.

Using log returns (instead of percentage returns) ensures time additivity and better approximates the Gaussian assumption of the HMM’s emission distributions.

#### `DIST_MA1y` - Distance (%) to 1-Year Moving Average of SPY (Refinitiv)

Measures the relative deviation of the SPY price from its 1 year moving average, capturing the long-term market trend.

It is computed as:

$$
\text{DIST\_MA1y}_t = \frac{P_t}{MA_{252,t}} - 1
$$

This feature reflects the structural trend or macro regime of the equity market:
persistent positive values indicate an extended uptrend, while sustained negative values suggest prolonged weakness or bear-market conditions.

In the HMM framework, DIST_MA1y provides slow-moving trend context, anchoring the model’s understanding of long-horizon market direction.

#### `DIST_MA3m` - Distance (%) to 3-Month Moving Average of SPY (Refinitiv)


Measures the short-to-medium-term momentum of SPY by comparing its price to the 3 month moving average.

It is computed as:

$$
\text{DIST\_MA3m}_t = \frac{P_t}{MA_{63,t}} - 1
$$

This indicator captures tactical market shifts such as 
corrections, rebounds, and shorter-term momentum reversals that often precede regime transitions in volatility or returns.  
Within the HMM, `DIST_MA3m` complements `DIST_MA1y` by adding **reactivity** to recent 
market conditions, helping the model identify early signs of regime change.

#### `RealVol` - SPY Realized Volatility (Refinitiv)

Weekly realized volatility of SPY, measuring actual price fluctuations.

#### `VOLUME` - SPY Log Change in Volume (Refinitiv)

Log change in trading volume, indicating shifts in market participation.

#### `RSI` - Relative Strength Index (5-period) (Refinitiv)

Momentum oscillator measuring speed and change of price movements.

#### `VIX_CHG` - Change in VIX (Ratio) (CBOE)

Ratio of current VIX to previous week's VIX, capturing volatility momentum.

#### `GARCH_1W` - GARCH Volatility Forecast

One-week ahead volatility forecast from GARCH model.

## Advanced Usage

### Custom Regime Multipliers

Manually specify risk levels for each regime:

```python
vol_results = model.get_vol_targets(
    base_vol_target=10,
    regime_multipliers={
        0: 1.5,  # High risk regime (150% of base)
        1: 1.0,  # Normal risk regime (100% of base)
        2: 0.5   # Low risk regime (50% of base)
    }
)
```

### Rank by Custom Feature

Rank regimes by any feature instead of Sharpe ratio:

```python
# Lower VIX = more risk (ascending order)
vol_results = model.get_vol_targets(
    base_vol_target=10,
    rank_by='VIX',
    rank_by_ascending=True,
    multiplier_range=[0.3, 1.7]
)

# Higher returns = more risk (descending order)
vol_results = model.get_vol_targets(
    base_vol_target=10,
    rank_by='LRET',
    rank_by_ascending=False,
    multiplier_range=[0.5, 1.5]
)
```

### Different Number of Regimes

```python
# 2 regimes (bull/bear)
model = HMMRegimePredictor(n_regimes=2)

# 4 regimes (more granular)
model = HMMRegimePredictor(n_regimes=4)
```

### Analyze Regime Characteristics

```python
model.fit()
model.analyze_regimes(verbose=True)
```

**Output includes:**
- Feature statistics per regime (mean, std)
- Transition matrix
- Regime persistence probabilities
- Average regime duration

### Visualization

```python
from src.HMM.model import plot_with_regime

plot_with_regime(vol_results, backtest=comp)
```

Overlays regime signals on cumulative returns plot:
- 🟢 Green shading: RISK_ON periods
- 🔴 Red shading: RISK_OFF periods

## Signal Categories

Volatility target multipliers are categorized into three risk signals:

| Signal | Multiplier Range | Interpretation |
|--------|------------------|----------------|
| **RISK_OFF** | < 0.8 | Defensive positioning, reduce exposure |
| **NEUTRAL** | 0.8 - 1.2 | Normal risk levels |
| **RISK_ON** | > 1.2 | Aggressive positioning, increase exposure |

## Technical Details

### No Look-Ahead Bias Design

The system is designed to prevent any look-ahead bias:

1. **Feature Engineering**: All features are lagged or computed from past data
   - VIX lagged by one week
   - MACROBUS shifted by one period
   
2. **Prediction Method**: Uses forward algorithm (not Viterbi)
   - Forward algorithm: Uses only past observations
   - Viterbi algorithm: Uses future data (avoided)
   
3. **Walk-Forward Testing**: Each prediction uses only available data
   - Warmup period from training data
   - Sequential predictions without future information
   
4. **Rolling Window**: Periodic refitting with expanding/rolling windows
   - Training window ends at prediction start date
   - No information leakage from future periods

### Regime Auto-Ranking

When `regime_multipliers=None`, regimes are automatically ranked:

#### Sharpe Ratio Mode (`rank_by='calc_sharpe'`)
1. Calculate Sharpe ratio for each regime: mean(LRET) / std(LRET)
2. Sort regimes by Sharpe ratio (descending)
3. Assign multipliers linearly from range
4. Best Sharpe → Highest multiplier

#### Custom Feature Mode (e.g., `rank_by='VIX'`)
1. Calculate mean of specified feature per regime
2. Sort regimes by feature value
3. Use `rank_by_ascending` to control direction
4. Assign multipliers linearly from range

**Example with 3 regimes:**
```
Range [0.5, 1.5]
Regimes ranked: [2, 0, 1] (best to worst)
Multipliers assigned:
  Regime 2 → 1.5 (best)
  Regime 0 → 1.0 (middle)
  Regime 1 → 0.5 (worst)
```

### Probability-Weighted Targets

Final volatility target for each week is probability-weighted:

$$
\text{Vol\_Target}_t = \text{Base\_Vol} \times \sum_{i=0}^{N-1} P(R_i | X_t) \times M_i
$$

Where:
- $P(R_i | X_t)$ = Probability of regime $i$ at time $t$
- $M_i$ = Multiplier for regime $i$
- $N$ = Number of regimes

This smooths transitions between regimes and accounts for uncertainty.

### Computational Considerations

- **Random Restarts**: 5-10 recommended (more = better but slower)
- **EM Iterations**: 100 usually sufficient
- **Rolling Window Frequency**: Quarterly balances adaptability and stability
- **Window Size**: 260 weeks (~5 years) provides good balance

## Complete Example

```python
from src.HMM.model import HMMRegimePredictor, rolling_window_predict, plot_with_regime
from src.HMM.features import features_df
from src.vol import backtest_target
import src.utils as utils
import matplotlib.pyplot as plt

# 1. Load features
features = features_df([
    'SLOPE_2Y_10Y', 'LRET', 'RealVol', 
    'DIST_MA3m', 'VOLUME', 'GARCH_1W'
])

# 2. Single-fit approach
print("=" * 70)
print("SINGLE FIT APPROACH")
print("=" * 70)

model = HMMRegimePredictor(n_regimes=3, covariance_type='full')
model.prepare_data(features).fit(n_iter=100, random_restarts=5)

# Analyze regimes
model.analyze_regimes(verbose=True)

# Generate targets
vol_results = model.get_vol_targets(base_vol_target=10)

# Backtest
comp = backtest_target(
    vol_results.loc[utils.TEST_WINDOW[0]:utils.TEST_WINDOW[-1], 'Vol_Target']
)
print("\nPerformance:")
print(comp.performance_table())

# 3. Rolling window approach
print("\n" + "=" * 70)
print("ROLLING WINDOW APPROACH")
print("=" * 70)

model2 = HMMRegimePredictor(n_regimes=3, logger_level='WARNING')
vol_results2 = rolling_window_predict(
    model2, features, 
    window_size=260, 
    refit_quarters=1
)

comp2 = backtest_target(
    vol_results2.loc[utils.TEST_WINDOW[0]:utils.TEST_WINDOW[-1], 'Vol_Target']
)
print("\nPerformance:")
print(comp2.performance_table())

# 4. Visualize
plot_with_regime(vol_results2, backtest=comp2)
plt.show()
```

## API Reference

### HMMRegimePredictor

#### Methods

| Method | Parameters | Returns | Description |
|--------|-----------|---------|-------------|
| `prepare_data` | `df`, `test_start_date` | `self` | Split data into train/test |
| `fit` | `n_iter`, `random_restarts` | `self` | Fit HMM on training data |
| `analyze_regimes` | `verbose` | None | Display regime characteristics |
| `predict` | `warmup_size` | DataFrame | Generate regime predictions |
| `get_vol_targets` | Multiple (see below) | DataFrame | Generate volatility targets |
| `predict_next_regime` | `X_history`, `return_probs` | array/int | Predict single regime |

#### get_vol_targets Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `base_vol_target` | float | 10 | Baseline volatility % |
| `regime_multipliers` | dict | None | Manual multipliers |
| `multiplier_range` | list | [0.5, 1.5] | Auto-multiplier range |
| `rank_by` | str | 'calc_sharpe' | Ranking feature |
| `rank_by_ascending` | bool | False | Ranking direction |
| `warmup_size` | int | 52 | Warmup period (weeks) |

### Helper Functions

#### rolling_window_predict

```python
rolling_window_predict(
    model,              # HMMRegimePredictor instance
    features,           # Full feature DataFrame
    window_size=260,    # Training window size (weeks)
    refit_quarters=1,   # Quarters between refits
    base_vol_target=10, # Base volatility target
    test_sdate=...,     # Test start date
    test_edate=...      # Test end date
)
```

#### plot_with_regime

```python
plot_with_regime(
    vol_results,  # DataFrame from get_vol_targets()
    backtest      # CompareStrategies object
)
```

#### features_df

```python
features_df(
    include=None,  # List of features to include
    exclude=None   # List of features to exclude
)
```

## Files

- `model.py`: Main HMM implementation
- `features.py`: Feature engineering
- `README.md`: This documentation

## Dependencies

```python
pandas >= 1.3.0
numpy >= 1.21.0
matplotlib >= 3.4.0
scikit-learn >= 0.24.0
hmmlearn >= 0.2.7
```
