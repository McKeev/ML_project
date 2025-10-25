"""
Logger setup utilities for the ML project.
"""
import logging
import sys
from pathlib import Path

try:
    import colorlog
    HAS_COLORLOG = True
except ImportError:
    HAS_COLORLOG = False


def setup_logger(
    name: str = __name__,
    level: int = logging.INFO,
    log_file: Path | str | None = None,
    format_string: str | None = None,
) -> logging.Logger:
    """
    Set up and configure a logger with console and optional file output.

    Parameters
    ----------
    name : str, optional
        Name of the logger. Default is the module name.
    level : int, optional
        Logging level (e.g., logging.DEBUG, logging.INFO).
        Default is logging.INFO.
    log_file : Path | str | None, optional
        Path to log file. If None, only console logging is used.
        Default is None.
    format_string : str | None, optional
        Custom format string for log messages. If None, uses default.
        Default is None.

    Returns
    -------
    logging.Logger
        Configured logger instance.

    Examples
    --------
    >>> logger = setup_logger('my_module', level=logging.DEBUG)
    >>> logger.info('This is an info message')

    >>> logger = setup_logger(
    ...     'my_module',
    ...     level=logging.DEBUG,
    ...     log_file='logs/app.log'
    ... )
    """
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Remove existing handlers to avoid duplicates
    logger.handlers.clear()

    # Default format
    if format_string is None:
        if HAS_COLORLOG:
            format_string = (
                '%(log_color)s%(asctime)s - %(name)s - %(levelname)s - '
                '%(message)s%(reset)s'
            )
        else:
            format_string = (
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )

    # Console handler with color support
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)

    if HAS_COLORLOG:
        # Use green for __main__ INFO messages, white for others
        info_color = 'bold_green' if name == '__main__' else 'white'

        formatter = colorlog.ColoredFormatter(
            format_string,
            log_colors={
                'DEBUG': 'blue',
                'INFO': info_color,
                'WARNING': 'light_yellow',
                'ERROR': 'bold_red',
                'CRITICAL': 'bold_white,bg_red',
            }
        )
    else:
        formatter = logging.Formatter(format_string)

    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler (if specified) - without colors
    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(log_path)
        file_handler.setLevel(level)

        # Use plain formatter for file (no colors)
        file_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        file_formatter = logging.Formatter(file_format)
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)

    return logger


__all__ = ['setup_logger']
