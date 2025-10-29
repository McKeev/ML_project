"""
File Name: main.py
Author: Christian Masek
Date: 2025-10-28
Description:
Backtesting the RNN trading strategy.
"""

# ----------------------------------------------------------------------------
# ============================== IMPORTS =====================================
# ----------------------------------------------------------------------------
# First Party Imports
import datetime as dt
# Third Party Imports
import pandas as pd
import matplotlib.pyplot as plt
# Local Imports
from src.vol import target_volatility
from src.vol import backtest_target
import src.utils as utils


# ----------------------------------------------------------------------------
# ============================= CONSTANTS ====================================
# ----------------------------------------------------------------------------


_DIR_ = utils.ROOT / 'src' / 'LSTM'


# ----------------------------------------------------------------------------
# ============================== CLASSES =====================================
# ----------------------------------------------------------------------------

# ----------------------------------------------------------------------------
# ============================= FUNCTIONS ====================================
# ----------------------------------------------------------------------------


def backtest() -> utils.CompareStrategies:
    predictions = pd.read_csv(
        _DIR_ / 'lstm_regime_values.csv',
        parse_dates=['Date'],
        index_col='Date'
    )['Regime']
    df = target_volatility(
        vol_target=predictions,
    )

    comp = utils.CompareStrategies(
        strat1_returns=df['underlying_returns'],
        strat2_returns=df['net_returns'],
        strat1_name='Buy and Hold SPY',
        strat2_name='LSTM Regime-based Target',
    )

    return comp


def plot_with_regime_LSTM():
    """
    Plot feature over time with regime shading.

    Parameters
    ----------
    vol_results : pd.DataFrame
        DataFrame with regime predictions and feature to plot.
    backtest : utils.CompareStrategies
        Backtest object for performance comparison.
    leverage : pd.Series or None, optional
        Leverage series to plot. Default is None.
    name : str or None, optional
        Title of the plot. Default is None.
    """

    predictions = pd.read_csv(
        _DIR_ / 'lstm_regime_values.csv',
        parse_dates=['Date'],
        index_col='Date'
    )['Regime']
    df = target_volatility(
        vol_target=predictions,
    )

    strat = backtest_target(predictions)

    print(strat.performance_table())

    comp = utils.CompareStrategies(
        strat1_returns=df['underlying_returns'],
        strat2_returns=df['net_returns'],
        strat1_name='Buy and Hold SPY',
        strat2_name='LSTM Regime-based Target',
    )

    fig = comp.cumret_vol(
        leverage=df['leverage'],
    )

    # Get the risk off areas
    risk_off = predictions[predictions == 5.0].index
    risk_off_periods = [
        (start, start + dt.timedelta(days=6), 'red') for start in risk_off
    ]
    # Get the risk on areas
    risk_on = predictions[predictions == 15.0].index
    risk_on_periods = [
        (start, start + dt.timedelta(days=6), 'green') for start in risk_on
    ]

    to_colour = risk_off_periods + risk_on_periods

    for ax in fig.axes[0:2]:
        for start, end, color in to_colour:
            ax.axvspan(start, end, color=color, alpha=0.2)

    return fig


# ----------------------------------------------------------------------------
# =============================== MAIN =======================================
# ----------------------------------------------------------------------------
if __name__ == '__main__':
    fig = plot_with_regime_LSTM()

    fig.show()

    plt.show()
