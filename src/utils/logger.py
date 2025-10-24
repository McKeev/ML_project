"""
Logger setup utilities for the ML project.
"""
import logging
import sys
from pathlib import Path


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
        format_string = (
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )

    formatter = logging.Formatter(format_string)

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler (if specified)
    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(log_path)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


__all__ = ['setup_logger']
