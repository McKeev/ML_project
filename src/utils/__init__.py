"""Utils package - commonly used utilities and constants."""

from .utils import (
    ROOT,                       # Project root directory
    DATA,                       # DATA directory
    DATA_RAW,                   # Raw data directory
    DATA_CLEAN,                 # Cleaned data directory
    TEST_WINDOW,                # Defined test window
    RF,                         # Risk-free rate (SOFR) during test window
    MEAN_RF,                    # Mean risk-free rate over test window
    SPY,                        # Weekly resampled SPY prices
    join_all,
    get_common_date_range,
    check_index_alignment
)
from .logger import setup_logger
from .analytics import CompareStrategies, performance, cumret

__all__ = [
    'ROOT',
    'DATA',
    'DATA_RAW',
    'DATA_CLEAN',
    'TEST_WINDOW',
    'RF',
    'MEAN_RF',
    'SPY',
    'join_all',
    'get_common_date_range',
    'check_index_alignment',
    'setup_logger',
    'CompareStrategies',
    'performance',
    'cumret',
]
