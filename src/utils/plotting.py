"""
File Name: plotting.py
Author: Cedric McKeever
Date: 2025-10-24
Description:
Plotting functions live here
"""

# ----------------------------------------------------------------------------
# ============================== IMPORTS =====================================
# ----------------------------------------------------------------------------
# First Party Imports
# Third Party Imports
import pandas as pd
# Local Imports
from .utils import setup_logger

# Setup logger
logger = setup_logger(__name__)

# ----------------------------------------------------------------------------
# ============================= CONSTANTS ====================================
# ----------------------------------------------------------------------------

# ----------------------------------------------------------------------------
# ============================== CLASSES =====================================
# ----------------------------------------------------------------------------


class ComparisonGraphs:

    def __init__(
        self,
        returns_strat1: pd.Series,
        returns_strat2: pd.Series,
    ) -> None:

        # Ensure same index
        if not returns_strat1.index.equals(returns_strat2.index):
            logger

        # Initialize attributes
        self.strat1_ret = returns_strat1
        self.strat2_ret = returns_strat2
        self.strat1_cumr = returns_strat1.pct_change().dropna()
        self.strat2_cumr = returns_strat2.pct_change().dropna()

    def cumret_vol():
        """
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
        """
        pass


# ----------------------------------------------------------------------------
# ============================= FUNCTIONS ====================================
# ----------------------------------------------------------------------------

# ----------------------------------------------------------------------------
# =============================== MAIN =======================================
# ----------------------------------------------------------------------------
if __name__ == '__main__':
    pass
