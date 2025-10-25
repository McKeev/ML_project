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
import pandas as pd
# Local Imports
import src.utils as utils
from src.vol import target_volatility

# ----------------------------------------------------------------------------
# ============================= CONSTANTS ====================================
# ----------------------------------------------------------------------------


TEX = utils.ROOT / 'materials' / 'final'
FIGURES = TEX / 'figures'
TABLES = TEX / 'tables'

# Create directories if they don't exist
FIGURES.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)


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


def to_tables(
    df: pd.DataFrame,
    filename: str,
    include_index: bool = False,
) -> None:
    """
    Save a DataFrame to the tables directory as a LaTeX table.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame to save.
    filename : str
        The filename to save the table as (without extension).
    """
    latex = df.to_latex(
        index=include_index,
        float_format="%.2f",
    )

    # Post-process LaTeX for special formatting
    latex = latex.replace('%', r'\%')
    with open(TABLES / f'{filename}.tex', 'w') as f:
        f.write(latex)


# ----------------------------------------------------------------------------
# =============================== MAIN =======================================
# ----------------------------------------------------------------------------
if __name__ == '__main__':
    df = target_volatility()
    comparison = utils.CompareStrategies(
        df['underlying_returns'],
        df['net_returns'],
        strat1_name='Buy and Hold SPY',
        strat2_name='10% Target Vol SPY',
    )
    fig = comparison.cumret_vol(name='10% Target Vol SPY (ridgeVol) vs SPY')
    table = comparison.performance_table()

    to_figures(fig, 'test_graph')
    to_tables(table, 'test_table')
