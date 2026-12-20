"""Unit tests for logging configuration."""

from __future__ import annotations

import logging

import pytest

from smartsense.exceptions import ConfigurationError
from smartsense.logging_config import configure_logging, get_logger


def test_configure_logging_and_get_logger() -> None:
    root_logger = configure_logging("DEBUG")
    assert root_logger.level == logging.DEBUG

    child = get_logger("pipeline")
    assert child.name == "smartsense.pipeline"


def test_configure_logging_rejects_invalid_level() -> None:
    with pytest.raises(ConfigurationError, match="Invalid log level"):
        configure_logging("TRACE")


def test_get_logger_rejects_blank_name() -> None:
    with pytest.raises(ConfigurationError, match="Logger name"):
        get_logger("   ")
