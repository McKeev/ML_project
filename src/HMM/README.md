# The Hidden Markov Model

## Resources

## Features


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
