"""
File Name: main.py
Author: Cedric McKeever
Date: 2025-10-25
Description:
The main entry point to generate tables and figures for the report
"""

# ----------------------------------------------------------------------------
# ============================== IMPORTS =====================================
# ----------------------------------------------------------------------------
# First Party Imports
# Third Party Imports
import matplotlib.pyplot as plt
# Local Imports
import src.utils as utils
from src.vol import target_volatility

# ----------------------------------------------------------------------------
# ============================= CONSTANTS ====================================
# ----------------------------------------------------------------------------


TEX = utils.ROOT / 'materials' / 'final'
FIGURES = TEX / 'figures'
TABLES = TEX / 'tables'


# ----------------------------------------------------------------------------
# ============================== CLASSES =====================================
# ----------------------------------------------------------------------------

# ----------------------------------------------------------------------------
# ============================= FUNCTIONS ====================================
# ----------------------------------------------------------------------------


def to_figures(fig: plt.Figure, filename: str) -> None:
    """
    Save a matplotlib figure to the figures directory.

    Parameters
    ----------
    fig : plt.Figure
        The figure to save.
    filename : str
        The filename to save the figure as (without extension).
    """
    fig.savefig(
        FIGURES / f'{filename}.pdf',  # PDF for LaTeX (vector format)
        format='pdf',
        bbox_inches='tight',
        facecolor='white',
        edgecolor='none',
    )


# ----------------------------------------------------------------------------
# =============================== MAIN =======================================
# ----------------------------------------------------------------------------
if __name__ == '__main__':
    df = target_volatility()
    print(df)
    comparison = utils.CompareStrategies(
        df['underlying_returns'],
        df['net_returns'],
        strat1_name='Buy and Hold SPY',
        strat2_name='10% Target Vol SPY',
    )
    fig = comparison.cumret_vol(name='10% Target Vol SPY (ridgeVol) vs SPY')

    to_figures(fig, 'test_graph')
