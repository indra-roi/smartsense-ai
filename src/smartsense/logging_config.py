"""Structured logging setup for SmartSense AI."""

from __future__ import annotations

import logging
import sys

from smartsense.config import VALID_LOG_LEVELS
from smartsense.exceptions import ConfigurationError

DEFAULT_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Configure the root 'smartsense' logger and return it."""
    normalized = level.upper().strip()
    if normalized not in VALID_LOG_LEVELS:
        raise ConfigurationError(
            f"Invalid log level '{level}'. Expected one of {sorted(VALID_LOG_LEVELS)}."
        )

    logger = logging.getLogger("smartsense")
    logger.setLevel(getattr(logging, normalized))
    logger.propagate = False

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(DEFAULT_LOG_FORMAT))
        logger.addHandler(handler)
    else:
        for handler in logger.handlers:
            handler.setLevel(getattr(logging, normalized))

    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the 'smartsense' namespace."""
    if not name or not name.strip():
        raise ConfigurationError("Logger name must be a non-empty string.")
    if name == "smartsense" or name.startswith("smartsense."):
        return logging.getLogger(name)
    return logging.getLogger(f"smartsense.{name}")
