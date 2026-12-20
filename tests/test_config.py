"""Unit tests for configuration, paths, and custom exceptions."""

from __future__ import annotations

from pathlib import Path

import pytest

from smartsense import __version__
from smartsense.config import AppConfig, load_config
from smartsense.exceptions import (
    ConfigurationError,
    DataGenerationError,
    DataValidationError,
    ExplanationError,
    FeatureEngineeringError,
    ModelEvaluationError,
    ModelNotReadyError,
    ModelPersistenceError,
    PreprocessingError,
    SmartSenseError,
)


def test_package_version_is_defined() -> None:
    assert isinstance(__version__, str)
    assert __version__ == "0.1.0"


def test_exception_hierarchy() -> None:
    for exc_cls in (
        ConfigurationError,
        DataGenerationError,
        DataValidationError,
        PreprocessingError,
        FeatureEngineeringError,
        ModelNotReadyError,
        ModelPersistenceError,
        ModelEvaluationError,
        ExplanationError,
    ):
        assert issubclass(exc_cls, SmartSenseError)


def test_load_config_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in (
        "GEMINI_API_KEY",
        "SMARTSENSE_LOG_LEVEL",
        "SMARTSENSE_DATA_MODE",
        "SMARTSENSE_RANDOM_SEED",
        "GEMINI_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)

    cfg = load_config(project_root=tmp_path, load_env_file=False)

    assert cfg.project_root == tmp_path.resolve()
    assert cfg.raw_data_dir == tmp_path.resolve() / "data" / "raw"
    assert cfg.processed_data_dir == tmp_path.resolve() / "data" / "processed"
    assert cfg.models_dir == tmp_path.resolve() / "models"
    assert cfg.reports_dir == tmp_path.resolve() / "reports"
    assert cfg.log_level == "INFO"
    assert cfg.data_mode == "synthetic"
    assert cfg.random_seed == 42
    assert cfg.gemini_api_key is None


def test_load_config_ignores_placeholder_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "your_gemini_api_key_here")
    cfg = load_config(project_root=tmp_path, load_env_file=False)
    assert cfg.gemini_api_key is None


def test_load_config_rejects_non_integer_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SMARTSENSE_RANDOM_SEED", "not_an_int")
    with pytest.raises(ConfigurationError, match="SMARTSENSE_RANDOM_SEED"):
        load_config(project_root=tmp_path, load_env_file=False)


def test_config_rejects_invalid_log_level(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="Invalid log_level"):
        AppConfig(
            project_root=tmp_path,
            raw_data_dir=tmp_path / "data" / "raw",
            processed_data_dir=tmp_path / "data" / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
            log_level="VERBOSE",
        )


def test_config_rejects_invalid_data_mode(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="Invalid data_mode"):
        AppConfig(
            project_root=tmp_path,
            raw_data_dir=tmp_path / "data" / "raw",
            processed_data_dir=tmp_path / "data" / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
            data_mode="hybrid",
        )


def test_config_rejects_negative_seed(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="random_seed"):
        AppConfig(
            project_root=tmp_path,
            raw_data_dir=tmp_path / "data" / "raw",
            processed_data_dir=tmp_path / "data" / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
            random_seed=-1,
        )


def test_ensure_directories_creates_expected_paths(tmp_path: Path) -> None:
    cfg = load_config(project_root=tmp_path, load_env_file=False)
    cfg.ensure_directories()

    assert cfg.raw_data_dir.is_dir()
    assert cfg.processed_data_dir.is_dir()
    assert cfg.models_dir.is_dir()
    assert cfg.reports_dir.is_dir()
