"""Logging configuration with dual handlers (console + file)."""

import logging
from pathlib import Path


def setup_logging() -> logging.Logger:
    """Configure and return the application logger.

    Sets up dual-handler logging:
    - Console handler at INFO level for user-visible output
    - File handler at DEBUG level for detailed diagnostics

    Returns:
        logging.Logger: Configured logger instance named 'shadowbox'.
    """
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)

    logger = logging.getLogger("shadowbox")
    logger.setLevel(logging.DEBUG)

    # Avoid adding duplicate handlers on Streamlit re-runs
    if logger.handlers:
        return logger

    # File handler - DEBUG level (captures everything)
    fh = logging.FileHandler(log_dir / "shadowbox.log")
    fh.setLevel(logging.DEBUG)

    # Console handler - INFO level (user-facing)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    )
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)

    return logger
