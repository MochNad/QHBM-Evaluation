"""
utils/logger.py — Logging configuration utility.
"""

import logging
import sys


def setup_logger(name: str = "qhbm",
                 verbose: bool = False) -> logging.Logger:
    """
    Configure and return a logger.

    Parameters
    ----------
    name    : logger name.
    verbose : if True, set level to DEBUG; otherwise INFO.

    Returns
    -------
    logger : configured logging.Logger instance.
    """
    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers
    if logger.handlers:
        return logger

    level = logging.DEBUG if verbose else logging.INFO
    logger.setLevel(level)

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)

    fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)-8s %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )
    handler.setFormatter(fmt)
    logger.addHandler(handler)

    return logger
