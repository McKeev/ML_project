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
import numpy as np
import pandas as pd
from scipy.stats import norm
# Local Imports
import src.utils as utils
from src.vol import target_volatility
import src.HMM as hmm
import src.LSTM as lstm

# Start logger
logger = utils.setup_logger(__name__)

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


class PopulateMaterials:

    def __init__(self) -> None:
        pass

    def run(self) -> None:
        self.fixed_volatility()
        self.LSTM()
        self.HMM()

    def fixed_volatility(self) -> None:

        # ---------------------- SPY vs 10% Target ----------------------
        def _create_comparison(df, name: str) -> utils.CompareStrategies:
            comparison = utils.CompareStrategies(
                df['underlying_returns'],
                df['net_returns'],
                strat1_name='Buy and Hold SPY',
                strat2_name=f'{name} Target',
            )
            return comparison

        # Load GARCH 1w predictions
        garch = pd.read_csv(
            utils.DATA_CLEAN / 'spy_features.csv',
            parse_dates=['date'],
            index_col=0
        )['garch_1w']
        garch = garch.loc[garch.index.day_name() == 'Friday']

        # Backtest fixed vol target with GARCH predictor
        garch_fixed = target_volatility(
            vol_target=10.0,
            predictor=garch
        )
        garch_comp = _create_comparison(garch_fixed, 'GARCH')
        to_figures(
            fig=garch_comp.cumret_vol(),
            filename='garch10_vs_spy'
        )

        # Backtest fixed vol target with ridgeVol predictor
        ridge_fixed = target_volatility(
            vol_target=10.0,
            predictor=None  # Default is ridgeVol
        )
        ridge_comp = _create_comparison(ridge_fixed, 'ridgeVol')
        to_figures(
            fig=ridge_comp.cumret_vol(),
            filename='ridge10_vs_spy'
        )

        # Create performance table
        garch_table = garch_comp.performance_table()
        ridge_table = ridge_comp.performance_table()

        # Combine tables
        vol_table = merge_performance_tables(garch_table, ridge_table)

        to_tables(
            df=vol_table,
            filename='fixed_vol_performance',
        )

        # ---------------------- COMPARING VOL ACCURACY ----------------------
        vol_range = list(range(1, 21, 1))
        garch_vols = [
            (
                vol,
                target_volatility(
                    vol_target=vol,
                    predictor=garch,
                    verbose=False
                )['net_returns'].std() * (252**0.5)
            ) for vol in vol_range
        ]

        ridgevol_vols = [
            (
                vol,
                target_volatility(
                    vol_target=vol,
                    predictor=None,  # Default is ridgeVol
                    verbose=False
                )['net_returns'].std() * (252**0.5)
            ) for vol in vol_range
        ]

        # Create scatter plot of vol target vs achieved vol
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(
            [vol for vol, _ in garch_vols],
            [vol for _, vol in garch_vols],
            label='GARCH',
            alpha=0.7
        )
        ax.scatter(
            [vol for vol, _ in ridgevol_vols],
            [vol for _, vol in ridgevol_vols],
            label='RidgeVol',
            alpha=0.7
        )
        ax.plot([1, 20], [1, 20], color='gray', linestyle='--', lw=1)
        ax.set_xlabel('Target Volatility (%)')
        ax.set_ylabel('Achieved Volatility (%)')
        ax.legend()
        to_figures(fig, 'vol_target_vs_achieved')

    def LSTM(self) -> None:
        """LSTM Figures and tables"""
        lstm_backtets = lstm.plot_with_regime_LSTM()
        to_figures(
            fig=lstm_backtets,
            filename='lstm_backtest'
        )

    def HMM(self) -> None:

        features = hmm.features_df(
            ['LRET', 'SLOPE_2Y_10Y', 'VOLUME', 'RealVol',
             'GARCH_1W', 'VIX_CHG', 'DIST_MA1m', 'DIST_MA1y']
        )

        # --------------------------- Fixed Regime ----------------------------
        fixed_model = hmm.HMMRegimePredictor(n_regimes=3)
        fixed_model.prepare_data(features).fit()  # Fit model

        training_states = fixed_model.regime_characteristics

        # Make df of training regimes - extract only 'mean' values
        training_states_df = pd.DataFrame(training_states).map(
            lambda x: x['mean'] if isinstance(x, dict) else x
        )
        training_states_df.index.name = 'Feature'
        training_states_df.columns = [
            f'Regime {i}' for i in training_states_df.columns
        ]

        to_tables(
            training_states_df.loc[['LRET', 'RealVol']],
            'hmm_fixed_train_regimes',
            include_index=True
        )

        # Produce transition figure (save yourself from reading this) ---------

        trans_matrix = fixed_model.hmm_model.transmat_

        # Create network diagram with bubbles and arrows
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(14, 8),
            gridspec_kw={'height_ratios': [1.5, 1], 'hspace': 0.15}
        )
        ax = ax1  # Use ax1 for the transition diagram
        ax.set_aspect('equal')
        ax.axis('off')

        # Position regimes horizontally
        n = fixed_model.n_regimes
        spacing = 4.5
        positions = [(i * spacing, 0) for i in range(n)]

        # Draw bubbles (regimes)
        bubble_radius = 0.7
        bubble_colors = ['lightgreen', 'lightblue', 'lightcoral']
        edge_colors = ['darkgreen', 'darkblue', 'darkred']
        for i, (x, y) in enumerate(positions):
            circle = plt.Circle(
                (x, y), bubble_radius, color=bubble_colors[i],
                ec=edge_colors[i], linewidth=2, zorder=3
            )
            ax.add_patch(circle)
            ax.text(
                x, y, f'Regime {i}',
                ha='center', va='center',
                fontsize=12, fontweight='bold', zorder=4
            )

        # Draw arrows for transitions
        for i in range(n):
            for j in range(n):
                prob = trans_matrix[i, j]
                if i == j:
                    # Self-loop (curved arrow above the node)
                    x, y = positions[i]
                    # Start from top of bubble, end at top of bubble
                    start_x = x - bubble_radius * 0.7
                    start_y = y + bubble_radius * 0.7
                    end_x = x + bubble_radius * 0.7
                    end_y = y + bubble_radius * 0.7
                    ax.annotate(
                        '', xy=(end_x, end_y), xytext=(start_x, start_y),
                        arrowprops=dict(
                            arrowstyle='->', lw=1.8,
                            color='gray', connectionstyle='arc3,rad=-0.7'
                        )
                    )
                    # Add label above the loop
                    ax.text(
                        x, y + 1.0, f'{prob*100:.1f}%',
                        fontsize=11, ha='center',
                        bbox=dict(boxstyle='round,pad=0.3',
                                  facecolor='white', alpha=0.8)
                    )
                else:
                    # Arrow between different regimes
                    x1, y1 = positions[i]
                    x2, y2 = positions[j]
                    # Adjust start/end to bubble edges
                    dx, dy = x2 - x1, y2 - y1
                    dist = (dx**2 + dy**2)**0.5
                    x1_adj = x1 + bubble_radius * dx / dist
                    y1_adj = y1 + bubble_radius * dy / dist
                    x2_adj = x2 - bubble_radius * dx / dist
                    y2_adj = y2 - bubble_radius * dy / dist

                    # Special handling for long-distance transitions (0<->2)
                    if abs(j - i) > 1:
                        # Route above for 0->2, below for 2->0
                        offset = 0.5 if i < j else -0.5
                        rad = -0.3 if i < j else -0.3
                    else:
                        # Adjacent regimes: offset to avoid overlap
                        offset = 0.2 if i < j else -0.2
                        rad = offset * 0

                    # Draw arrow with curvature
                    ax.annotate(
                        '', xy=(x2_adj, y2_adj + offset),
                        xytext=(x1_adj, y1_adj + offset),
                        arrowprops=dict(
                            arrowstyle='->', lw=1.8,
                            color='gray', alpha=1,
                            connectionstyle=f'arc3,rad={rad}'
                        )
                    )
                    # Add probability label at midpoint
                    mid_x = (x1_adj + x2_adj) / 2
                    # Adjust label position for long-distance transitions
                    if abs(j - i) > 1:
                        label_offset = 1.6 if i < j else -1.5
                    else:
                        label_offset = offset
                    mid_y = (y1_adj + y2_adj) / 2 + label_offset
                    ax.text(
                        mid_x, mid_y, f'{prob*100:.1f}%',
                        fontsize=11, ha='center',
                        bbox=dict(boxstyle='round,pad=0.3',
                                  facecolor='white', alpha=0.8)
                    )

        ax.set_xlim(-1, (n-1) * spacing + 1)
        ax.set_ylim(-2, 2)

        # ADD PLOT FOR EMISSIONS BELOW
        # Histogram of LRET distributions by regime

        # Get mean and std values from training_states
        lret_means = [training_states[i]['LRET']['mean'] for i in range(n)]
        lret_stds = [training_states[i]['LRET']['std'] for i in range(n)]

        # Create x range that covers all distributions
        all_means_stds = [(m, s) for m, s in zip(lret_means, lret_stds)]
        x_min = min(m - 3*s for m, s in all_means_stds)
        x_max = max(m + 3*s for m, s in all_means_stds)
        x_range = np.linspace(x_min, x_max, 500)

        # Plot distribution for each regime
        for i in range(n):
            mean = lret_means[i]
            std = lret_stds[i]

            # Calculate PDF
            pdf = norm.pdf(x_range, mean, std)

            # Plot filled distribution
            ax2.fill_between(
                x_range, pdf,
                alpha=0.4,
                color=bubble_colors[i],
                label=f'Regime {i}'
            )
            # Plot outline
            ax2.plot(
                x_range, pdf,
                color=edge_colors[i],
                linewidth=2
            )

        ax2.set_xlabel('Log Returns (LRET)', fontsize=11)
        ax2.axvline(x=0, color='black', linewidth=0.8, linestyle='--')

        # Remove y-axis and spines
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        ax2.spines['left'].set_visible(False)
        ax2.spines['bottom'].set_visible(True)
        ax2.get_yaxis().set_visible(False)

        # Constrain ax2 width
        ax2.set_xlim(x_min, x_max)

        # Adjust ax2 position to center it and make it narrower
        pos1 = ax1.get_position()
        pos2 = ax2.get_position()
        # Make ax2 narrower (60% of ax1 width) and center it
        width_factor = 0.6
        new_width = pos1.width * width_factor
        left_offset = (pos1.width - new_width) / 2
        ax2.set_position([
            pos1.x0 + left_offset,
            pos2.y0,
            new_width,
            pos2.height
        ])

        # Add arrows from nodes to distributions (emission arrows)
        from matplotlib.patches import ConnectionPatch

        for i in range(n):
            node_x, node_y = positions[i]
            mean = lret_means[i]

            # Adjust horizontal position for edge regimes
            if i == 0:
                target_x = mean - 3  # Shift left for regime 0
            elif i == 2:
                target_x = mean + 3  # Shift right for regime 2
            else:
                target_x = mean  # Keep centered for regime 1

            # Create connection from bottom of node to top of distribution
            con = ConnectionPatch(
                xyA=(node_x, node_y - bubble_radius),
                coordsA=ax1.transData,
                xyB=(target_x, ax2.get_ylim()[1] * 1.00),
                coordsB=ax2.transData,
                arrowstyle='-|>',
                linestyle='--',
                lw=3,
                color=edge_colors[i],
                alpha=0.3,
                zorder=0
            )
            fig.add_artist(con)

        plt.tight_layout()
        to_figures(fig, 'hmm_transition')

        # ----------------- Okay, can read again :) -----------------

        # Results of fixed regime HMM on test data
        vol_fixed = fixed_model.get_vol_targets()

        # Get performance vs SPY
        results_fixed = target_volatility(vol_fixed['Vol_Target'])

        # Create comp object
        fixed_comp = utils.CompareStrategies(
            results_fixed['underlying_returns'],
            results_fixed['net_returns'],
            strat1_name='Buy and Hold SPY',
            strat2_name='HMM, One Shot',
        )

        # Now for dynamic regime
        vol_dynamic = hmm.window_predict(
            model=hmm.HMMRegimePredictor(
                n_regimes=3, logger_level='WARNING'
            ),
            features=features,
            refit_quarters=1,
            window=520,          # 10 years
        )

        # Get performance vs SPY
        results_dynamic = target_volatility(vol_dynamic['Vol_Target'])

        # Create comp object
        dynamic_comp = utils.CompareStrategies(
            results_dynamic['underlying_returns'],
            results_dynamic['net_returns'],
            strat1_name='Buy and Hold SPY',
            strat2_name='HMM, 10Y',
        )

        # Create performance table
        hmm_perf_table = merge_performance_tables(
            fixed_comp.performance_table(),
            dynamic_comp.performance_table()
        )

        to_tables(
            df=hmm_perf_table,
            filename='hmm_performance',
        )

        # Generating the backtest figure
        hmm_backtest = hmm.plot_with_regime(
            vol_results=vol_dynamic,
            backtest=dynamic_comp,
            leverage=results_dynamic['leverage'],
        )

        to_figures(
            fig=hmm_backtest,
            filename='hmm_backtest'
        )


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
    logger.info(f"Saved figure as {filename}.pdf")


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
    logger.info(f"Saved table as {filename}.tex")


def merge_performance_tables(
    table1: pd.DataFrame,
    table2: pd.DataFrame
) -> pd.DataFrame:
    """Merge two performance tables side by side."""
    return table1.join(
        table2.iloc[:, 2:],  # Skip 'Metric' and 'Buy and Hold SPY'
        how='left'
    )


def main() -> None:
    populate = PopulateMaterials()
    populate.run()


# ----------------------------------------------------------------------------
# =============================== MAIN =======================================
# ----------------------------------------------------------------------------
if __name__ == '__main__':
    populate = PopulateMaterials()
    populate.HMM()
