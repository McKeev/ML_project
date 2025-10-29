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
import src.HMM as hmm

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

        # Combine horizontally: SPY once, then both strategies as columns
        # Drop duplicate SPY column from ridge_table
        vol_table = garch_table.join(
            ridge_table.iloc[:, 2:],  # Skip 'Metric' and 'Buy and Hold SPY'
            how='left'
        )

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


def main() -> None:
    populate = PopulateMaterials()
    populate.run()


# ----------------------------------------------------------------------------
# =============================== MAIN =======================================
# ----------------------------------------------------------------------------
if __name__ == '__main__':
    populate = PopulateMaterials()
    populate.HMM()
