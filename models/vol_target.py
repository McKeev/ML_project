""""
Testing out a simple volatility targetting system.
"""

# First-Party Imports
from pathlib import Path

# Third-Party Imports
import pandas as pd
import matplotlib.pyplot as plt


def infer_leverage(
    prediction: pd.Series,
    target: int = 10,
):
    """
    Determines the leverage needed to target a specific volatility level.

    Parameters
    ----------
    prediction : pd.Series
        Series of predicted volatility estimates (in percentage points).
    target : int, optional
        Target volatility level (in percentage points). Default is 10.

    Returns
    -------
    pd.Series
        Series of leverage values.
    """
    # Calculate the leverage
    leverage = (target / prediction).clip(lower=0)

    return leverage


def apply_leverage(
    returns: pd.Series,
    leverage: pd.Series,
    risk_free: pd.Series = None,
):
    """
    Applies the leverage to the returns.

    Parameters
    ----------
    returns : pd.Series
        Series of asset returns (in percentage points). NOT LOG RETURNS.
    leverage : pd.Series
        Series of leverage values.
    risk_free : pd.Series, optional
        Series of risk-free returns (in percentage points). Default is None.
        It should be aligned with the returns index (ie end of that day rate).

    Returns
    -------
    pd.Series
        Series of leveraged returns.
    """
    returns = returns.copy()
    leverage = leverage.copy()

    # Build the temp df to align the indices
    df = pd.concat([returns, leverage], axis=1)
    df.columns = ['returns', 'leverage']

    # Frontfill leverage
    df['leverage'] = df['leverage'].ffill()

    # Calculate leveraged returns
    df['levered_returns'] = df['returns'] * df['leverage']

    if risk_free is not None:
        risk_free.name = 'rf'
        # Add risk-free returns
        df = pd.concat([df, risk_free], axis=1)

        # Add risk free returns
        df['rf_return'] = df['rf'] * (1 - df['leverage'])

        df['net_returns'] = df['levered_returns'] + df['rf_return']

    else:
        df['net_returns'] = df['levered_returns']

    # Calculate cumulative returns
    df['cum_returns'] = (1 + df['net_returns'] / 100).cumprod() - 1

    return df


if __name__ == "__main__":

    ROOT = Path(__file__).parent.parent

    # -------- Load Data --------
    spy = pd.read_excel(
        ROOT / 'data' / 'raw' / 'spy.xlsx',
        parse_dates=['Exchange Date'],
        index_col=0
    )['Close']
    spy_returns = spy.pct_change().dropna() * 100

    garch = pd.read_csv(
        ROOT / 'data' / 'cleaned' / 'spy_features.csv',
        parse_dates=['Date'],
        index_col=0
    )['garch_1w']
    garch = garch.loc[garch.index.day_name() == 'Friday']

    rf = pd.read_csv(
        ROOT / 'data' / 'cleaned' / 'ust_all.csv',
        parse_dates=['Date'],
        index_col=0
    )['UST_2Y']   # TODO Don't have any better right now
    rf = ((1 + rf/100) ** (1/252) - 1) * 100  # Daily risk-free rate

    # ------- Determine Period -------
    start = '2020-01-01'
    end = '2025-09-01'
    spy_returns = spy_returns.loc[start:end]
    garch = garch.loc[start:end]
    rf = rf.loc[start:end]

    # ------- Backtest -------
    leverage = infer_leverage(garch, target=15)
    strategy = apply_leverage(spy_returns, leverage, risk_free=rf)

    plt.plot(strategy['net_returns'], label='Strategy Returns')
    plt.plot(spy_returns, label='SPY Returns', alpha=0.5)
    plt.legend()
    plt.show()
