"""
File Name: main.py
Author: Cedric McKeever
Date: 2025-10-20
Description:
    Main file for Hidden Markov Model (HMM) implementation.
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
from src.vol import target_volatility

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


def predict_regimes(
    start_date=None,
    end_date=None,
    return_vol_targets=True
) -> pd.DataFrame:
    """
    Predict market regimes (Bull/Neutral/Bear) using trained HMM.

    This function:
    1. Loads the trained HMM model, scaler, and configuration
    2. Generates features for the specified date range
    3. Predicts regimes using the HMM
    4. Optionally maps regimes to volatility targets

    Parameters
    ----------
    start_date : datetime-like, optional
        Start date for predictions. If None, uses TEST_WINDOW start.
    end_date : datetime-like, optional
        End date for predictions. If None, uses TEST_WINDOW end.
    return_vol_targets : bool, default=True
        If True, includes 'vol_target' column with regime-based targets.
        Bull: 15%, Neutral: 10%, Bear: 5%

    Returns
    -------
    pd.DataFrame
        DataFrame with Date index and columns:
        - 'regime': Regime name (Bull/Neutral/Bear)
        - 'vol_target': Target volatility (%) [if return_vol_targets=True]

    Examples
    --------
    >>> # Get regime predictions for test period
    >>> regimes = predict_regimes()
    >>> print(regimes.head())
                    regime  vol_target
    Date
    2020-01-03     Neutral        10.0
    2020-01-10        Bear         5.0
    ...

    >>> # Use with volatility targeter
    >>> from src.vol import targetting
    >>> results = targetting.target_volatility(
    ...     vol_target=regimes['vol_target'],
    ...     start=regimes.index.min(),
    ...     end=regimes.index.max()
    ... )

    Notes
    -----
    - Predictions are Friday-based (end of week data)
    - In production, use Friday's prediction for Monday trading
    - Model files must exist in src/HMM/ directory
    """
    import pickle
    from pathlib import Path

    # Load model artifacts
    model_dir = Path(__file__).parent
    model_path = model_dir / 'hmm_model.pkl'
    scaler_path = model_dir / 'scaler.pkl'
    config_path = model_dir / 'hmm_config.pkl'

    # Check files exist
    for path in [model_path, scaler_path, config_path]:
        if not path.exists():
            raise FileNotFoundError(
                f"Model artifact not found: {path}\n"
                "Run building.ipynb to train and save the model first."
            )

    # Load artifacts
    with open(model_path, 'rb') as f:
        model = pickle.load(f)

    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)

    with open(config_path, 'rb') as f:
        config = pickle.load(f)

    logger.info("✅ Loaded HMM model and artifacts")

    # Get features
    features = features_df()

    # Filter to date range
    if start_date is not None:
        features = features.loc[start_date:]
    if end_date is not None:
        features = features.loc[:end_date]

    # Select and scale features
    selected_features = config['selected_features']
    X = features[selected_features].values
    X_scaled = scaler.transform(X)

    # Predict regimes
    regime_ids = model.predict(X_scaled)
    regime_names = [config['regime_map'][r] for r in regime_ids]

    # Create result DataFrame
    result = pd.DataFrame(
        {'regime': regime_names},
        index=features.index
    )

    # Add vol targets if requested
    if return_vol_targets:
        result['vol_target'] = result['regime'].map(config['vol_target_map'])

    logger.info(
        f"✅ Generated {len(result)} regime predictions "
        f"({result.index.min()} to {result.index.max()})"
    )

    # Log regime distribution
    regime_counts = result['regime'].value_counts()
    logger.info(f"Regime distribution:\n{regime_counts}")

    return result


def features_df() -> pd.DataFrame:
    """
    Create a DataFrame containing features for the HMM.

    Combines multiple data sources into a single weekly DataFrame with
    the following features:
    - VIX: CBOE Volatility Index
    - SLOPE_2Y_10Y: Treasury yield curve slope (10Y - 2Y)
    - MACROBUS: Equity Market Volatility - Macro Uncertainty Index
    - HY_SPREAD: BofA US High Yield Option-Adjusted Spread
    - LRET: SPY weekly log returns
    - DIST_MA3m: Distance from 3-month moving average (%)
    - DIST_MA1y: Distance from 1-year moving average (%)

    All data is resampled to weekly frequency (Friday close), forward-filled,
    and filtered to the common date range where all features have data.

    Returns
    -------
    pd.DataFrame
        DataFrame with Date index (weekly, Fridays) and float columns for
        each feature. Date range: earliest complete data to end of test window.
    """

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
            pl.col('DIST_MA3m'),
            pl.col('DIST_MA1y')
        )
        .drop_nulls()
    )

    # Merge all features to one df
    df = utils.join_all(features).sort('Date')

    # Should start at latest start date
    sdate, _ = utils.get_common_date_range(df)

    df = (
        df
        .with_columns(
            pl.all().fill_null(strategy='forward')  # FFill
        )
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

    # Example 1: Get features
    print("=" * 80)
    print("EXAMPLE 1: Generate Features")
    print("=" * 80)
    features = features_df()
    print(f"\nFeatures shape: {features.shape}")
    print(f"Date range: {features.index.min()} to {features.index.max()}")
    print(f"\nFirst 5 rows:\n{features.head()}")

    # Example 2: Get regime predictions with vol targets
    print("\n" + "=" * 80)
    print("EXAMPLE 2: Predict Regimes (Test Period)")
    print("=" * 80)
    try:
        regimes = predict_regimes()
        print(f"\nPredictions shape: {regimes.shape}")
        print("\nRegime distribution:")
        print(regimes['regime'].value_counts())
        print(f"\nFirst 10 predictions:\n{regimes.head(10)}")
        print(f"\nLast 10 predictions:\n{regimes.tail(10)}")
    except FileNotFoundError as e:
        print(f"\n⚠️  {e}")
        print("Run building.ipynb to train the model first.")

    regimes_test = regimes.loc[utils.TEST_WINDOW[0]:utils.TEST_WINDOW[-1]]

    regimes_test.to_csv('regimes.csv')

    results = target_volatility(regimes_test['vol_target'])
    comp = utils.CompareStrategies(
        results['underlying_returns'],
        results['net_returns'],
        'SPY',
        'Regime'
    )
    print(comp.performance_table())
    comp.cumret_vol()
    plt.show()
