"""
File Name: features.py
Author: Cedric McKeever
Date: 2025-10-20
Description:
    Main file to create and process features for the HMM.
"""

# ----------------------------------------------------------------------------
# ============================== IMPORTS =====================================
# ----------------------------------------------------------------------------
# First Party Imports
# Third Party Imports
import pandas as pd
import polars as pl
# Local Imports
import src.utils as utils

# Set up logger
logger = utils.setup_logger(__name__)

# ----------------------------------------------------------------------------
# ============================= CONSTANTS ====================================
# ----------------------------------------------------------------------------

# ----------------------------------------------------------------------------
# ============================== CLASSES =====================================
# ----------------------------------------------------------------------------

# ----------------------------------------------------------------------------
# ============================= FUNCTIONS ====================================
# ----------------------------------------------------------------------------


def features_df(
    include: list[str] | None = None,
    exclude: list[str] | None = None,
) -> pd.DataFrame:
    """
    Create a DataFrame containing features for the HMM.

    Combines multiple data sources into a single weekly DataFrame with
    the following features:
    - VIX: CBOE Volatility Index
    - VIX_CHG: Change in VIX (ratio)
    - SLOPE_2Y_10Y: Treasury yield curve slope (10Y - 2Y)
    - MACROBUS: Equity Market Volatility - Macro Uncertainty Index
    - HY_SPREAD: BofA US High Yield Option-Adjusted Spread
    - LRET: SPY weekly log returns
    - RealVol: SPY realized volatility
    - VOLUME: SPY log change in volume
    - DIST_MA1m: Distance from 1-month moving average (%)
    - DIST_MA3m: Distance from 3-month moving average (%)
    - DIST_MA1y: Distance from 1-year moving average (%)
    - GARCH_1W: 1-week ahead GARCH(1,1) volatility forecast
    - RSI: Relative Strength Index (5-period)

    All data is resampled to weekly frequency (Friday close), forward-filled,
    and filtered to the common date range where all features have data.

    Parameters
    ----------
    include : list[str] | str | None, optional
        Features to include. If None, includes all available features.
        Default is None.
    exclude : list[str] | str | None, optional
        Features to exclude. If None, excludes no features.

    Returns
    -------
    pd.DataFrame
        DataFrame with Date index (weekly, Fridays) and float columns for
        each feature. Date range: earliest complete data to end of test window.
    """
    # Standardize parameters
    if isinstance(include, str):
        include = [include]
    if isinstance(exclude, str):
        exclude = [exclude]

    all_features = [
        'VIX',
        'VIX_CHG',
        'SLOPE_2Y_10Y',
        'MACROBUS',
        'HY_SPREAD',
        'LRET',
        'RealVol',
        'VOLUME',
        'DIST_MA1m',
        'DIST_MA3m',
        'DIST_MA1y',
        'GARCH_1W',
        'RSI'
    ]

    if include is None and exclude is None:
        include = all_features
    elif include is None and exclude is not None:
        include = [feat for feat in all_features if feat not in exclude]
    elif include is not None and exclude is None:
        pass
    else:
        raise ValueError("Only one of 'include' or 'exclude' should be set.")

    features = []

    features.append(
        pl.scan_csv(utils.DATA_CLEAN / 'vix_cor.csv', try_parse_dates=True)
        .select(
            pl.col('').alias('Date'),
            pl.col('vix').alias('VIX')
        )
        .drop_nulls()
    )

    features.append(
        pl.scan_csv(utils.DATA_CLEAN / 'ust_all.csv', try_parse_dates=True)
        .select(
            pl.col('Date'),
            pl.col('SLOPE_2Y_10Y')
        )
        .drop_nulls()
    )

    features.append(
        pl.scan_csv(utils.DATA_RAW / 'EMVMACROBUS.csv', try_parse_dates=True)
        .sort('observation_date')
        .select(
            # Shift by one to prevent data leakage
            pl.col('observation_date').alias('Date'),
            pl.col('EMVMACROBUS').shift(1).alias('MACROBUS')
        )
        .drop_nulls()
    )

    features.append(
        pl.scan_csv(
            utils.DATA_RAW / 'BoFA_US_HY_spread.csv',
            try_parse_dates=True
        )
        .select(
            pl.col('observation_date').alias('Date'),
            pl.col('BAMLH0A0HYM2').alias('HY_SPREAD')
        )
        .drop_nulls()
    )

    features.append(
        pl.scan_csv(utils.DATA_CLEAN / 'spy_longer.csv', try_parse_dates=True)
        .select(
            pl.col('Date'),
            pl.col('SPY_LRET_1W').alias('LRET'),
            pl.col('SPY_VOL_1W').alias('RealVol'),
            pl.col('DIST_MA1m'),
            pl.col('DIST_MA3m'),
            pl.col('DIST_MA1y'),
            pl.col('GARCH_1W'),
        )
        .drop_nulls()
    )

    features.append(
        pl.scan_csv(
            utils.DATA_CLEAN / 'spy_features.csv', try_parse_dates=True
        )
        .select(
            pl.col('date').alias('Date'),
            pl.col('lchg_volume_spy').alias('VOLUME')
        )
    )

    features.append(
        pl.scan_csv(
            utils.DATA_CLEAN / 'spy_technical.csv', try_parse_dates=True
        )
        .select(
            pl.col('Date').cast(pl.Date).alias('Date'),
            pl.col('RSI_5').alias('RSI'),
        )
    )

    # Merge all features to one df
    df = utils.join_all(features).sort('Date')

    # Should start at latest start date
    sdate, _ = utils.get_common_date_range(df)

    df = (
        df
        # Make it end of week data (FRI corresponds to weekly close)
        .group_by_dynamic(
            'Date',
            every='1w',
            start_by='friday',
            closed='right',
            label='right'
        )
        .agg(pl.all().last())
        # Only keep data within full window
        .filter(
            pl.col('Date').is_between(sdate, utils.TEST_WINDOW[-1])
        )
        # Get change in VIX
        .with_columns(
            (pl.col('VIX') / pl.col('VIX').shift(1)).alias('VIX_CHG')
        )
        .select(['Date'] + include)
        .with_columns(pl.all().fill_null(strategy='forward'))  # FFill
    ).collect()

    # --------- Data checks ---------

    # EVERY date should be 7 days apart
    date_diffs = df.select(
        pl.col('Date').diff().alias('date_diff')
    ).to_series().drop_nulls().unique()
    if len(date_diffs) > 1:
        logger.warning(
            f"Unique date differences (days): {date_diffs.to_list()}"
        )
    else:
        logger.info("All date differences are consistent.")

    # Should not have any nulls
    null_counts = df.select(
        pl.all().is_null().sum()
    ).to_series()
    if null_counts.sum() > 0:
        logger.warning(f"Null counts per column:\n{null_counts}")
    else:
        logger.info("No null values found in the DataFrame.")

    # Convert to pandas with Date as index and all columns as float
    pdf = df.to_pandas().set_index('Date')
    return pdf.astype(float)


# ----------------------------------------------------------------------------
# =============================== MAIN =======================================
# ----------------------------------------------------------------------------
if __name__ == '__main__':

    import matplotlib.pyplot as plt
    import seaborn as sns
    features = features_df()
    print(features.head())
    sns.heatmap(
        features.corr(),
        annot=True,
        fmt=".2f",
        cmap='coolwarm',
        center=0
    )
    plt.title('Feature Correlation Matrix')
    plt.show()
