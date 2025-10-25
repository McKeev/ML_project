"""
File Name: analytics.py
Author: Cedric McKeever
Date: 2025-10-24
Description:
Utility functions for analyzing and comparing trading strategies.
"""

# ----------------------------------------------------------------------------
# ============================== IMPORTS =====================================
# ----------------------------------------------------------------------------
# First Party Imports
# Third Party Imports
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gmean
# Local Imports
from .utils import setup_logger, MEAN_RF

# Setup logger
logger = setup_logger(__name__)

# ----------------------------------------------------------------------------
# ============================= CONSTANTS ====================================
# ----------------------------------------------------------------------------

# ----------------------------------------------------------------------------
# ============================== CLASSES =====================================
# ----------------------------------------------------------------------------


class CompareStrategies:

    def __init__(
        self,
        strat1_returns: pd.Series,
        strat2_returns: pd.Series,
        strat1_name: str | None = None,
        strat2_name: str | None = None,
    ) -> None:

        # Ensure same index
        if not strat1_returns.index.equals(strat2_returns.index):
            logger

        # Initialize attributes
        self.strat1_ret = strat1_returns
        self.strat2_ret = strat2_returns
        self.strat1_name = strat1_name if strat1_name else strat1_returns.name
        self.strat2_name = strat2_name if strat2_name else strat2_returns.name

        self.strat1 = performance(self.strat1_ret)
        self.strat2 = performance(self.strat2_ret)

    def performance_table(self) -> pd.DataFrame:
        """
        Create a performance comparison table for the two strategies.
        CAUTION: Returns strings formatted for display.

        Returns
        -------
        pd.DataFrame
            DataFrame with performance metrics for both strategies.
        """
        data = {
            'Metric': ['Annualized Return', 'Annualized Volatility',
                       'Sharpe Ratio', 'Maximum Drawdown'],
            self.strat1_name: [
                f'{self.strat1['ret']:.2f}%',
                f'{self.strat1['vol']:.2f}%',
                f'{self.strat1['SR']:.2f}',
                f'{self.strat1['Max DD']:.2f}%',
            ],
            self.strat2_name: [
                f'{self.strat2['ret']:.2f}%',
                f'{self.strat2['vol']:.2f}%',
                f'{self.strat2['SR']:.2f}',
                f'{self.strat2['Max DD']:.2f}%'
            ]
        }
        return pd.DataFrame(data)

    def cumret_vol(
        self,
        leverage: pd.Series | None = None,
        name: str | None = None,
    ) -> plt.Figure:

        fig, axes = plt.subplots(
            2,
            1,
            figsize=(12, 8),
            sharex=True,
            gridspec_kw={'height_ratios': [2, 1]}
        )

        fat = 3

        # ---------- First subplot: Cumulative Returns ----------

        axes[0].plot(
            cumret(self.strat1_ret),
            color='blue',
            alpha=0.4,
            label=self.strat1_name,
            linewidth=fat
        )

        axes[0].plot(
            cumret(self.strat2_ret),
            color='darkblue',
            label=self.strat2_name,
            linewidth=fat
        )
        axes[0].set_title(
            'Cumulative Returns Comparison',
            weight='bold'
        )

        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # ---------- Second subplot: Returns Comparison with Leverage ---------
        ax2_left = axes[1]

        # Plot returns on left y-axis
        vol_width = 2

        ax2_left.plot(
            self.strat2_ret,
            color='black',
            label=f'{self.strat2_name} Returns',
            linewidth=vol_width
        )

        ax2_left.plot(
            self.strat1_ret,
            color='blue',
            alpha=0.4,
            label=f'{self.strat1_name} Returns',
            linewidth=vol_width
        )

        ax2_left.set_ylabel('Returns (%)', color='black')
        ax2_left.tick_params(axis='y', labelcolor='black')
        ax2_left.set_ylim(-6, 6)

        # Plot leverage on right y-axis if provided
        if leverage is not None:
            ax2_right = ax2_left.twinx() if leverage is not None else None
            ax2_right.plot(
                leverage,
                color='red',
                linestyle='--',
                label='Leverage',
                linewidth=vol_width-0.5
            )
            ax2_right.set_ylabel('Leverage', color='red', weight='bold')
            ax2_right.tick_params(axis='y', labelcolor='red')
            extra = ' and Leverage'
        else:
            extra = ''

        axes[1].set_title(f'Volatility{extra}', weight='bold')
        axes[1].grid(True, alpha=0.3)

        if name is not None:
            fig.suptitle(name, weight='bold', fontsize=16)

        fig.tight_layout()
        return fig


# ----------------------------------------------------------------------------
# ============================= FUNCTIONS ====================================
# ----------------------------------------------------------------------------


def performance(
    returns: pd.Series,
    rf: float = MEAN_RF,
    freq: int = 252,
    verbose: bool = False
) -> dict:
    """
    Compute key performance metrics from a return series.

    Parameters
    ----------
    returns : pd.Series
        Periodic returns in percentage (e.g., daily).
    rf : float, optional
        Risk-free rate in percentage per annum. Default is MEAN_RF (mean SOFR
        over the test window).
    freq : int, optional
        Number of periods per year (252 for daily, 52 for weekly,
        12 for monthly). Default is 252.
    verbose : bool, optional
        If True, prints the performance metrics to console. Default is False.

    Returns
    -------
    dict
        A dictionary containing the following performance metrics:

        - 'ret' : float
            Annualized geometric return in percentage.
        - 'vol' : float
            Annualized volatility (standard deviation) in percentage.
        - 'SR' : float
            Sharpe ratio (excess return per unit of risk).
        - 'Max DD' : float
            Maximum drawdown in percentage (largest peak-to-trough decline).

    Notes
    -----
    - Input returns should be in percentage format (e.g., 1.5 for 1.5%)
    - The function converts percentage returns to decimal for calculations
    - Geometric mean is used for return calculations to account for compounding
    - Maximum drawdown is calculated as the largest cumulative loss from a peak

    Examples
    --------
    >>> import pandas as pd
    >>> returns = pd.Series([1.0, -0.5, 2.0, 1.5, -1.0])
    >>> metrics = performance(returns, rf=2.0, freq=252, verbose=True)
    Performance Metrics:
    -----------------------
      ret     :    XX.XX
      vol     :    XX.XX
      SR      :     X.XX
      Max DD  :    -X.XX
    """

    # Convert percentage to decimal
    returns = returns.copy() / 100
    rf = rf / 100

    # Calculate metrics
    geom_return = gmean(1 + returns) - 1
    annualized_return = (1 + geom_return) ** freq - 1
    annualized_vol = returns.std() * (freq ** 0.5)
    sharpe_ratio = (annualized_return - rf) / annualized_vol
    max_drawdown = (
        (returns + 1).cumprod().div((returns + 1).cumprod().cummax()) - 1
    ).min()

    # Output dictionary
    out = {
        'ret': annualized_return * 100,
        'vol': annualized_vol * 100,
        'SR': sharpe_ratio,
        'Max DD': max_drawdown * 100
    }

    if verbose:
        print('Performance Metrics:')
        print('-----------------------')
        for key, value in out.items():
            print(f"  {key:<8}: {value:>8.2f}")

    return out


def cumret(
    returns: pd.Series
) -> pd.Series:
    """
    Calculate cumulative returns from a returns series (%).
    """
    cum_returns = (1 + returns / 100).cumprod()
    return cum_returns * 100  # Convert back to percentage (starting at 100%)


# ----------------------------------------------------------------------------
# =============================== MAIN =======================================
# ----------------------------------------------------------------------------
if __name__ == '__main__':
    pass
