""""
Testing out a simple volatility targetting system.
"""

# First-Party Imports
from pathlib import Path
import datetime as dt

# Third-Party Imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def infer_leverage(
    prediction: pd.Series,
    target: int = 10,
) -> pd.Series:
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

    # We use data up to t to make prediction, so leverage is applied t+1
    leverage = leverage.resample('D').mean()
    leverage = leverage.shift(3)  # Shift by 3 days bc WE
    leverage = leverage.ffill()
    return leverage.dropna()


def apply_leverage(
    returns: pd.Series,
    leverage: pd.Series,
    risk_free: pd.Series = None,
) -> pd.DataFrame:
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

    # Drop NaNs
    df = df.dropna()

    # Calculate cumulative returns
    df['cum_returns'] = (1 + df['net_returns'] / 100).cumprod()

    return df


def performance_metrics(returns: pd.Series, r: float = 0) -> dict:
    """
    Calculates performance metrics for the given returns.

    Parameters
    ----------
    returns : pd.Series
        Series of returns (in percentage points).
    r : float, optional
        Risk-free rate (in percentage points). Default is 0.

    Returns
    -------
    dict
        Dictionary containing performance metrics.
    """
    # Annualized Return
    ann_return = returns.mean() * 252

    # Annualized Volatility
    ann_vol = returns.std() * np.sqrt(252)

    # Sharpe Ratio
    sharpe_ratio = (ann_return - r) / ann_vol

    # Maximum Drawdown
    cum_returns = (1 + returns / 100).cumprod()
    rolling_max = cum_returns.cummax()
    drawdown = (cum_returns - rolling_max) / rolling_max
    max_drawdown = drawdown.min()

    return {
        'arthm_return': ann_return,
        'vol': ann_vol,
        'sr': sharpe_ratio,
        'max_dd': max_drawdown * 100,
    }


def backtest(
    start,
    end,
    predictor,
    name,
    vol_target=10,
):
    # ================================
    # -------- Load Data --------
    spy = pd.read_excel(
        ROOT / 'data' / 'raw' / 'spy.xlsx',
        parse_dates=['Exchange Date'],
        index_col=0
    )['Close']
    spy_returns = spy.pct_change(fill_method=None).dropna() * 100

    rf = pd.read_excel(
        ROOT / 'data' / 'raw' / 'FRED.xlsx',
        parse_dates=['Effective Date'],
        index_col=0
    )
    rf = rf.loc[rf['Rate Type'] == 'EFFR', 'Rate (%)']
    rf = ((1 + rf/100) ** (1/252) - 1) * 100  # Daily risk-free rate
    rf = rf.sort_index()

    start = dt.datetime.strptime(start, '%Y-%m-%d')
    end = dt.datetime.strptime(end, '%Y-%m-%d')

    # ================================
    # ------- Backtest -------
    leverage = infer_leverage(predictor, target=vol_target)

    # Time period stuff
    if leverage.index[0] > start:
        # If the first leverage date is after the first return date,
        # we need to adjust the start date
        start = leverage.index[0]
        print(f"Adjusted start date to {start} due to leverage data.")
    spy_returns = spy_returns.loc[start:end]
    predictor = predictor.loc[start:end]
    rf = rf.reindex(spy_returns.index).ffill()

    strategy = apply_leverage(spy_returns, leverage, risk_free=rf)
    filename = f'{name}_performance.csv'
    strategy.to_csv(
        ROOT / 'models' / filename
    )

    # ================================
    # ------ Performance Metrics ------
    metrics_strat = performance_metrics(strategy['net_returns'], r=2)
    metrics_spy = performance_metrics(spy_returns, r=2)

    print("Strategy Metrics:", metrics_strat)
    print("SPY Metrics:", metrics_spy)

    # ================================
    # ------- Plots -------
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True,
                             gridspec_kw={'height_ratios': [2, 1]})

    fat = 3
    # First subplot: Cumulative Returns
    axes[0].plot(
        (1 + spy_returns / 100).cumprod(),
        color='blue',
        alpha=0.4,
        label=f'SPY  ->  SR = {metrics_spy['sr']:.2f}',
        linewidth=fat
    )
    label = (
        f"SPY (volatility-targeted, {vol_target}%)  "
        f"->  SR = {metrics_strat['sr']:.2f}"
    )
    axes[0].plot(
        strategy['cum_returns'],
        color='darkblue',
        label=label,
        linewidth=fat
    )
    axes[0].set_title(
        f'Cumulative Returns Comparison ({name})',
        weight='bold'
    )
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Second subplot: Returns Comparison with Leverage (dual y-axis)
    ax2_left = axes[1]
    ax2_right = ax2_left.twinx()

    # Plot returns on left y-axis
    vol_width = 2
    ax2_left.plot(
        strategy['net_returns'],
        color='black',
        label='Strategy Returns',
        linewidth=vol_width
    )
    ax2_left.plot(
        spy_returns,
        color='blue',
        alpha=0.4,
        label='SPY Returns',
        linewidth=vol_width
    )
    ax2_left.set_ylabel('Returns (%)', color='black')
    ax2_left.tick_params(axis='y', labelcolor='black')
    ax2_left.set_ylim(-6, 6)

    # Plot leverage on right y-axis
    ax2_right.plot(
        strategy['leverage'],
        color='red',
        linestyle='--',
        label='Strategy Leverage',
        linewidth=vol_width-0.5
    )
    ax2_right.set_ylabel('Leverage', color='red', weight='bold')
    ax2_right.tick_params(axis='y', labelcolor='red')

    axes[1].set_title('Volatility and Leverage', weight='bold')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    # Save with high quality and meaningful filename
    filename = f'{name}_vol_target.png'
    plt.savefig(
        ROOT / 'visuals' / filename,
        dpi=300,             # High resolution
        bbox_inches='tight',  # Tight bounding box
        facecolor='white',    # White background
        edgecolor='none'      # No edge color
    )


if __name__ == "__main__":

    ROOT = Path(__file__).parent.parent

    garch = pd.read_csv(
        ROOT / 'data' / 'cleaned' / 'spy_features.csv',
        parse_dates=['date'],
        index_col=0
    )['garch_1w']
    garch = garch.loc[garch.index.day_name() == 'Friday']

    custom = pd.read_csv(
        ROOT / 'models' / 'custom_predictions.csv',
        parse_dates=['date'],
        index_col=0
    )['predicted_vol']

    backtest(
        start='2020-01-06',
        end='2025-09-01',
        predictor=custom,
        name='CUSTOM',
        vol_target=10,
    )
