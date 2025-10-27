"""
We use volatility targeting to adjust our exposure (size) based on predicted
volatility levels. This module provides functions to infer the necessary
leverage to achieve a desired volatility target.
"""

from .targetting import target_volatility, backtest_target

__all__ = [
    'target_volatility',
    'backtest_target',
]
