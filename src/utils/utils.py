from pathlib import Path
from functools import reduce
import datetime as dt
import warnings

import polars as pl
import pandas as pd

from .logger import setup_logger

# Suppress openpyxl warning about default style
warnings.filterwarnings('ignore', category=UserWarning, module='openpyxl')

# Setup logger
logger = setup_logger(__name__)


# ----------------------------------------------------------------------------
# ============================= CONSTANTS ====================================
# ----------------------------------------------------------------------------


ROOT = Path(__file__).resolve().parent.parent.parent
DATA = ROOT / 'data'
DATA_RAW = DATA / 'raw'
DATA_CLEAN = DATA / 'cleaned'

# Defined test window
TEST_WINDOW = [dt.datetime(2020, 1, 1), dt.datetime(2025, 8, 31)]

# Risk free rate over the test window
RF = pd.read_excel(
    DATA_RAW / 'FRED.xlsx',
    parse_dates=['Effective Date'],
    index_col=0
    )
RF = RF.loc[
    (RF.index >= TEST_WINDOW[0])
    & (RF.index <= TEST_WINDOW[1])
    & (RF['Rate Type'] == 'SOFR'),
    'Rate (%)'
].sort_index()
RF.index.name = 'Date'
RF.name = 'SOFR'
MEAN_RF = RF.mean()

SPY = pd.read_csv(
    DATA_CLEAN / 'spy_longer.csv',
    parse_dates=['Date'],
    index_col=0,
).resample('W-FRI').last()


# ----------------------------------------------------------------------------
# ============================= FUNCTIONS ====================================
# ----------------------------------------------------------------------------


def join_all(frames: list[pl.LazyFrame], how: str = "full") -> pl.LazyFrame:
    """
    Join a list of LazyFrames together on 'Date', keeping a single Date column.

    Parameters
    ----------
    frames : list[pl.LazyFrame]
        List of LazyFrames to join. Each must have a 'Date' column.
    how : str, optional
        Join type: 'full', 'outer', 'left', etc. Default is 'full'.

    Returns
    -------
    pl.LazyFrame
        Combined LazyFrame with one unified 'Date' column.
    """
    if not frames:
        raise ValueError("frames list is empty")

    def _join(left: pl.LazyFrame, right: pl.LazyFrame) -> pl.LazyFrame:
        return (
            left.join(right, on="Date", how=how)
            .with_columns(pl.coalesce(["Date", "Date_right"]).alias("Date"))
            .drop("Date_right")
        )

    return reduce(_join, frames)


def get_common_date_range(df: pl.DataFrame | pl.LazyFrame) -> tuple:
    """
    Get the common date range across all columns.

    Returns the latest start date (where each column first has data) and
    the earliest end date (where each column last has data). This gives
    the date range where all columns overlap.

    Parameters
    ----------
    df : pl.DataFrame | pl.LazyFrame
        DataFrame with a 'Date' column and data columns to analyze.

    Returns
    -------
    tuple
        (latest_start_date, earliest_end_date) - the overlapping date range.

    Examples
    --------
    >>> df = pl.DataFrame({
    ...     'Date': ['2020-01-01', '2020-01-02', '2020-01-03', '2020-01-04'],
    ...     'col1': [None, 1, 2, 3],
    ...     'col2': [1, 2, 3, None]
    ... })
    >>> get_common_date_range(df)
    (datetime.date(2020, 1, 2), datetime.date(2020, 1, 3))
    """
    # Collect if LazyFrame
    if isinstance(df, pl.LazyFrame):
        df = df.collect()

    if 'Date' not in df.columns:
        raise ValueError("DataFrame must have a 'Date' column")

    # Get all data columns (exclude Date)
    data_cols = [col for col in df.columns if col != 'Date']

    if not data_cols:
        raise ValueError("No data columns found (only Date column)")

    # For each column, find first and last non-null date
    start_dates = []
    end_dates = []

    for col in data_cols:
        non_null = df.filter(pl.col(col).is_not_null())

        if len(non_null) > 0:
            start_dates.append(non_null['Date'].min())
            end_dates.append(non_null['Date'].max())

    if not start_dates or not end_dates:
        raise ValueError('All columns contain only null values')

    # Latest of the start dates (where all columns have begun)
    latest_start = max(start_dates)

    # Earliest of the end dates (where first column ends)
    earliest_end = min(end_dates)

    logger.info(
        f'Common date range: {latest_start} to {earliest_end}'
    )

    return (latest_start, earliest_end)


def check_index_alignment(prediction: pd.Series,
                          target: pd.Series,
                          normalize: bool = True,
                          name: str = "check_index_alignment") -> None:
    """
    Ensure that two Series have identical indexes.

    Parameters
    ----------
    prediction : pd.Series
        First series (typically model predictions).
    target : pd.Series
        Second series (typically true or target values).
    normalize : bool, default True
        If True, standardizes datetime index dtypes to datetime64[ns] and
        removes index names before comparison.
    name : str, default "check_index_alignment"
        Optional label for clearer error messages.

    Raises
    ------
    ValueError
        If the Series indexes differ in values, dtype, or metadata
        after optional normalization.
    """

    pred_idx = prediction.index
    targ_idx = target.index

    if normalize:
        # Try to convert to datetime, but keep original if conversion fails
        try:
            pred_idx = pd.to_datetime(pred_idx).rename(None)
        except (ValueError, TypeError):
            pass  # Keep original index if not convertible

        try:
            targ_idx = pd.to_datetime(targ_idx).rename(None)
        except (ValueError, TypeError):
            pass  # Keep original index if not convertible

        if (
            pd.api.types.is_datetime64_any_dtype(pred_idx)
            and pd.api.types.is_datetime64_any_dtype(targ_idx)
        ):
            pred_idx = pred_idx.astype("datetime64[ns]")
            targ_idx = targ_idx.astype("datetime64[ns]")

    if not pred_idx.equals(targ_idx):
        missing_in_pred = targ_idx.difference(pred_idx)
        missing_in_targ = pred_idx.difference(targ_idx)
        logger.error(
            f"[{name}] Indexes must align, behaviour might be unexpected.\n"
            f"Missing in prediction: {missing_in_pred.to_list()[:5]}...\n"
            f"Missing in target: {missing_in_targ.to_list()[:5]}...\n"
            "Prediction index dtype/name: "
            f"{pred_idx.dtype} / {pred_idx.name}\n"
            f"Target index dtype/name: {targ_idx.dtype} / {targ_idx.name}"
        )
