"""Utils package - commonly used utilities and constants."""

from .utils import (
    ROOT,                       # Project root directory
    DATA,                       # DATA directory
    DATA_RAW,                   # Raw data directory
    DATA_CLEAN,                 # Cleaned data directory
    TEST_WINDOW,                # Defined test window
    RF,                         # Risk-free rate (SOFR) during test window
    MEAN_RF,                    # Mean risk-free rate over test window
    join_all,
    get_common_date_range,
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
    'join_all',
    'get_common_date_range',
    'setup_logger',
    'CompareStrategies',
    'performance',
    'cumret',
]
