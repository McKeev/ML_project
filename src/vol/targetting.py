""""
Module for implementing volatility-targeting strategies using leverage.
"""

# First-Party Imports
import datetime as dt
import warnings

# Third-Party Imports
import pandas as pd

# Local Imports
from src.utils import (
    CompareStrategies,
    setup_logger,
    check_index_alignment,
    DATA_RAW,
    TEST_WINDOW,
    ROOT,
    RF,
)

# Suppress openpyxl warning about default style
warnings.filterwarnings('ignore', category=UserWarning, module='openpyxl')

# Set up logger
logger = setup_logger(__name__)


def infer_leverage(
    prediction: pd.Series,
    target: pd.Series,
) -> pd.Series:
    """
    Determines the leverage needed to target a specific volatility level.

    Parameters
    ----------
    prediction : pd.Series
        Series of predicted volatility estimates (in percentage points).
    target : pd.Series
        Target volatility level (in percentage points).

    Returns
    -------
    pd.Series
        Series of leverage values.
    """
    # Check indexes are aligned
    check_index_alignment(prediction, target)

    # Calculate the leverage
    leverage = (target / prediction).clip(lower=0)

    # We use data up to t to make prediction, so leverage is applied t+1
    leverage = leverage.resample('D').last()
    leverage = leverage.shift(3)  # Shift by 3 days bc WE
    leverage = leverage.ffill()
    leverage = leverage.dropna()
    if leverage.empty:
        logger.error("Leverage series is empty after processing.")
        raise ValueError("Leverage series is empty after processing.")
    return leverage


def infer_leverage_fixed(
    prediction: pd.Series,
    target: float | int,
) -> pd.Series:
    """
    Determines the leverage needed to target a specific volatility level.

    Parameters
    ----------
    prediction : pd.Series
        Series of predicted volatility estimates (in percentage points).
    target : float | int
        Target volatility level (in percentage points).

    Returns
    -------
    pd.Series
        Series of leverage values.
    """

    # Create a Series for target with the same index as prediction
    target_series = pd.Series(target, index=prediction.index)

    return infer_leverage(prediction, target_series)


def apply_leverage(
    leverage: pd.Series,
    returns: pd.Series | None = None,
    rf: pd.Series | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Applies the leverage to the returns.

    Parameters
    ----------
    leverage : pd.Series
        Series of leverage values.
    returns : pd.Series, optional
        Series of asset returns (in percentage points). NOT LOG RETURNS.
        Default is None, in which case SPY returns are used.
    rf : pd.Series, optional
        Series of risk-free returns (in percentage points). Default is None.
        It should be aligned with the returns index (ie end of that day rate).
        Default is None, in which case FRED EFFR rates are used.
    verbose : bool, default=True
        If False, suppresses WARNING level logging messages.

    Returns
    -------
    pd.DataFrame
        DataFrame with details of the returns.
    """
    if returns:
        returns = returns.copy()
    else:
        spy = pd.read_excel(
            DATA_RAW / 'spy.xlsx',
            parse_dates=['Exchange Date'],
            index_col=0
        )['Close']
        returns = spy.pct_change(fill_method=None).dropna() * 100

    if rf:
        rf = rf.copy()
    else:
        rf = RF
        rf = ((1 + rf/100) ** (1/252) - 1) * 100  # Daily risk-free rate
        rf = rf.sort_index()

    # Name the series for use in df
    returns.name = 'underlying_returns'
    leverage.name = 'leverage'
    rf.name = 'rf'

    # Determine start and end dates based on leverage
    sdate = leverage.index[0]
    edate = leverage.index[-1]

    # Build the temp df to align the indices
    df = returns.loc[sdate:edate].to_frame().join(leverage, how='left')
    df.index.name = 'Date'

    if df['leverage'].isna().sum() > 0:
        logger.error(
            "Leverage has NaNs after joining with returns. "
            "These will be dropped."
        )

    # Drop NaNs
    df = df.dropna()

    # Calculate leveraged returns
    df['levered_returns'] = df['underlying_returns'] * df['leverage']

    # Add risk-free returns
    df = df.join(rf, how='left')

    if df['rf'].isna().sum() > 0:
        logger.warning(
            "Risk-free returns have NaNs after joining. "
            "These will be frontfilled."
        ) if verbose else None
        df['rf'] = df['rf'].ffill()

    # Add risk free returns
    df['rf_return'] = df['rf'] * (1 - df['leverage'])

    df['net_returns'] = df['levered_returns'] + df['rf_return']

    # Drop NaNs
    df = df.dropna()

    return df


def target_volatility(
    vol_target: float | pd.Series = 10.0,
    returns: pd.Series | None = None,
    rf: pd.Series | None = None,
    start: dt.datetime = TEST_WINDOW[0],
    end: dt.datetime = TEST_WINDOW[1],
    predictor: pd.Series | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Implement a volatility-targeting strategy using leverage.

    This function creates a leveraged portfolio that targets a specific
    volatility level by dynamically adjusting leverage based on predicted
    volatility. The strategy uses predicted volatility to determine the
    optimal leverage ratio, applies it to SPY returns, and accounts for
    the cost of leverage using the risk-free rate.

    Parameters
    ----------
    vol_target : float | int | pd.Series, default=10.0
        Target volatility level in percentage points (annualized).
        Can be either:
        - float: Fixed target volatility for the entire period
        - pd.Series: Time-varying target volatility
    returns : pd.Series | None, default=None
        Series of asset returns (in percentage points). If None, uses SPY
        daily returns.
    rf : pd.Series | None, default=None
        Series of risk-free returns (in percentage points). If None, uses
        FRED SOFR rates.
    start : dt.datetime, default=TEST_WINDOW[0]
        Start date for the strategy backtest.
    end : dt.datetime, default=TEST_WINDOW[1]
        End date for the strategy backtest.
    predictor : pd.Series | None, default=None
        Series of predicted volatility estimates (in percentage points).
        If None, uses the default ridgeVol model predictions from
        'src/vol/ridgeVol.csv'.
    verbose : bool, default=True
        If False, suppresses WARNING level logging messages.

    Returns
    -------
    pd.DataFrame
        DataFrame with Date index and the following columns:
        - underlying_returns: defaults to SPY daily returns (%)
        - leverage: Applied leverage ratio
        - levered_returns: Returns multiplied by leverage (%)
        - rf: Daily risk-free rate (%)
        - rf_return: Cost of leverage = rf * (1 - leverage) (%)
        - net_returns: levered_returns + rf_return (%)

    Examples
    --------
    >>> # Fixed 10% volatility target
    >>> strategy = target_volatility(vol_target=10.0)
    >>> print(strategy.head(3))
                underlying_returns   leverage   ..  net_returns
    Date
    2020-01-06            0.381502   0.951035   ..     0.363121
    2020-01-07           -0.281177   0.951035   ..     0.000299
    2020-01-08            0.532953   0.951035   ..     0.000299

    Notes
    -----
    - Leverage is calculated as: leverage = target_vol / predicted_vol
    - Leverage is shifted by 3 days to avoid look-ahead bias (predictions
      made on Friday are applied the following Monday)
    - The strategy accounts for financing costs using the effective federal
      funds rate (EFFR) as the risk-free rate
    - Net returns = leveraged returns + rf * (1 - leverage), where the
      second term represents the return on unleveraged cash.
    """

    # Default predictor is our ridgeVol model
    if predictor is None:
        predictor = pd.read_csv(
            ROOT / 'src' / 'vol' / 'ridgeVol.csv',
            parse_dates=['date'],
            index_col=0
        )['predicted_vol']
    predictor = predictor.loc[start:end]

    # Infer the leverage needed to achieve vol target
    if isinstance(vol_target, float) or isinstance(vol_target, int):
        leverage = infer_leverage_fixed(predictor, target=vol_target)
    elif isinstance(vol_target, pd.Series):
        leverage = infer_leverage(predictor, target=vol_target)
    else:
        raise TypeError(
            'vol_target must be float, int or pd.Series, '
            f'got {type(vol_target)}'
        )
    # Time period stuff
    if leverage.index[0] > start:
        # If the first leverage date is after the first return date,
        # we need to adjust the start date
        start = leverage.index[0]
        if verbose:
            logger.info(
                f"Adjusted start date to {start} due to leverage data."
            )

    # Apply the leverage
    strategy = apply_leverage(
        leverage,
        returns=returns,
        rf=rf,
        verbose=verbose
    )

    return strategy


def backtest_target(
    vol_target: float | pd.Series = 10.0,
    returns: pd.Series | None = None,
    rf: pd.Series | None = None,
    start: dt.datetime = TEST_WINDOW[0],
    end: dt.datetime = TEST_WINDOW[1],
    predictor: pd.Series | None = None,
    verbose: bool = True,
) -> CompareStrategies:
    """
    Backtest a target volatility strategy.

    Parameters
    ----------
    vol_target : float or pd.Series, optional
        Target volatility in percentage (e.g., 10.0 for 10% annualized).
        Default is 10.0.
    returns : pd.Series, optional
        Underlying asset returns in percentage. If None, uses SPY returns.
    rf : pd.Series, optional
        Risk-free rate series in percentage. If None, uses default RF.
    start : datetime, optional
        Start date for backtest. Default is start of TEST_WINDOW.
    end : datetime, optional
        End date for backtest. Default is end of TEST_WINDOW.
    predictor : pd.Series, optional
        Volatility predictor series. If None, uses default ridgeVol predictor.
    verbose : bool, optional
        If True, enables verbose logging. Default is True.

    Returns
    -------
    CompareStrategies
        Object containing comparison results between strategy and underlying.
    """
    # Call the target_volatility function from vol module
    df = target_volatility(
        vol_target=vol_target,
        returns=returns,
        rf=rf,
        start=start,
        end=end,
        predictor=predictor,
        verbose=verbose
    )
    comp = CompareStrategies(
        strat1_returns=df['underlying_returns'],
        strat2_returns=df['net_returns'],
        strat1_name='Underlying Asset',
        strat2_name='Strategy'
    )
    return comp


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    # Can also compare to this
    garch = pd.read_csv(
        ROOT / 'data' / 'cleaned' / 'spy_features.csv',
        parse_dates=['date'],
        index_col=0
    )['garch_1w']
    garch = garch.loc[garch.index.day_name() == 'Friday']

    results = target_volatility()
    comp = CompareStrategies(
        strat1_returns=results['underlying_returns'],
        strat2_returns=results['net_returns'],
        strat1_name='SPY',
        strat2_name='SPY, 10% Vol Target'
    )
    comp.cumret_vol(name='Performance of Vol Targeting Strategy, RidgeVol')
    plt.show()
