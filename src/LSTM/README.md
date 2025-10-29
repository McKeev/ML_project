# RNN

## Resources

## Features


### Volatility


#### `VIX` - Volatility Index

VIX measures market expectation of near term volatility conveyed by stock index option prices. 
Often referred to as the "Fear Index", this feature measures market sentiment.

#### `GARCH_1D_1W` - Volatility Estimates

The GARCH (1,1) model estimates time-varying volatility of SPY returns by modeling conditional heteroskedasticity — periods when high volatility clusters together. It accounts for both recent shocks in returns and past levels of volatility.

The daily (GARCH_1D) and weekly (GARCH_1W) variants capture short-term and medium-term volatility dynamics, respectively.


#### `PARKINSON_VOL` - Parkinson’s Range-Based Volatility Estimator

Measures historical volatility using intraday price ranges rather than closing prices alone. It is computed from the logarithmic ratio of daily high and low prices, which provides an efficient estimator of true price variation under the assumption of continuous trading.


### Macro


#### `EARNINGS BINARY` - Company's Quarterly Earnings Announcement Indication

This feature identifies weeks corresponding to quarterly corporate earnings releases, which often trigger heightened market activity and short-term volatility in the SPY ETF.
It is 1 when the most of the earnings results are expected (usually 1st month after a quarter end)

#### `SLOPE_2Y_10Y` - 10-Year Minus 2-Year Treasury Yield Spread (FRED)

The 10-Year–2-Year Treasury Yield Spread measures the difference between the yield on the U.S. 10-year Treasury note and the 2-year Treasury note.
It reflects investors’ expectations for future growth, inflation, and monetary policy.

A **positive** slope (long yields > short yields) typically signals expectations of sustained economic expansion and normal monetary conditions.

An **inverted** slope (short yields > long yields) often precedes economic slowdowns or recessions, as markets anticipate rate cuts.


#### `CURVATURE_2Y_5Y_10Y` - Treasury Yield Curve Curvature (FRED)

The Treasury Yield Curve Curvature represents the non-linear shape of the yield curve, capturing bending between the short-, medium-, and long-term maturities — specifically the 2-year, 5-year, and 10-year U.S. Treasury yields.

A positive curvature indicates a “hump-shaped” curve, where medium-term yields are relatively higher — typically associated with stable or transitional economic conditions.
A negative curvature signals a “U-shaped” yield curve, where both short and long maturities yield more than the middle term — often a sign of policy uncertainty or late-cycle dynamics.


#### `INV_2Y_10Y` Inverted 2-Year/10-Year Treasury Yield Indicator (FRED)

It is a binary feature that captures whether the US treasury yield curve between 2 year and 10 year maturities is inverted i.e, when the yield on the 2 year Treasury Note exceeds the 10 Year Note.

Yield curve inversion is a key economic signal, historically preceding most U.S. recessions. It reflects market expectations that short-term rates, influenced by monetary policy tightening, will eventually decline in response to slowing growth or easing inflation.


#### `FOMC BINARY` Federal Open Market Committee Event Indicator (FRED)

This binary feature flags the FOMC meetings and announcements which directly affect the monetory policy. The binary 1 is taken a week before the FOMC meeting and 0 otherwise to adjust the position on Fridays. This feature allows models to account for regime shifts and volatility spikes associated with monetary policy decisions.


### Technicals


#### `EMA_5` 5-Day Exponential Moving Average

Moving Average Exponential smooths short-term price fluctuations by assigning more weight to recent SPY price data. It responds quickly to new information which is good capture short-term momentum.


#### `RSI_5_14`  Relative Strength Index

RSI measures the magnitude and velocity of price changes to assess momentum and also assess overbought or oversold conditions. RSI above 60 indicates overbought conditions and below 40 signals oversold.

RSI_5 Day (usually considered too short of a window) reacts faster to short bursts of activity, and RSI_14 Day captures sustained trends

