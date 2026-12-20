"""Application configuration and environment validation for SmartSense AI."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from smartsense.exceptions import ConfigurationError

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - fallback when dotenv is not installed
    load_dotenv = None

VALID_LOG_LEVELS: frozenset[str] = frozenset(
    {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
)
VALID_DATA_MODES: frozenset[str] = frozenset({"synthetic", "real"})


@dataclass(frozen=True, slots=True)
class AppConfig:
    """Validated runtime configuration for SmartSense AI."""

    project_root: Path
    raw_data_dir: Path
    processed_data_dir: Path
    models_dir: Path
    reports_dir: Path
    log_level: str = "INFO"
    data_mode: str = "synthetic"
    random_seed: int = 42
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_api_key: str | None = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate configuration values and raise ConfigurationError on failure."""
        for attr_name in (
            "project_root",
            "raw_data_dir",
            "processed_data_dir",
            "models_dir",
            "reports_dir",
        ):
            if not isinstance(getattr(self, attr_name), Path):
                raise ConfigurationError(
                    f"{attr_name} must be a pathlib.Path instance."
                )

        normalized_level = self.log_level.upper().strip()
        if normalized_level not in VALID_LOG_LEVELS:
            raise ConfigurationError(
                f"Invalid log_level '{self.log_level}'. "
                f"Expected one of {sorted(VALID_LOG_LEVELS)}."
            )

        normalized_mode = self.data_mode.lower().strip()
        if normalized_mode not in VALID_DATA_MODES:
            raise ConfigurationError(
                f"Invalid data_mode '{self.data_mode}'. "
                f"Expected one of {sorted(VALID_DATA_MODES)}."
            )

        if not isinstance(self.random_seed, int) or self.random_seed < 0:
            raise ConfigurationError(
                f"random_seed must be a non-negative integer, got {self.random_seed!r}."
            )

        if not self.gemini_model or not self.gemini_model.strip():
            raise ConfigurationError("gemini_model must be a non-empty string.")

    def ensure_directories(self) -> None:
        """Create required data, model, and report directories if missing."""
        for directory in (
            self.raw_data_dir,
            self.processed_data_dir,
            self.models_dir,
            self.reports_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def resolve_project_root(start_path: Path | None = None) -> Path:
    """Resolve the SmartSense AI repository root directory."""
    if start_path is not None:
        return start_path.resolve()
    return Path(__file__).resolve().parents[2]


def _parse_random_seed(raw_seed: str) -> int:
    try:
        return int(raw_seed.strip())
    except ValueError as exc:
        raise ConfigurationError(
            f"Invalid SMARTSENSE_RANDOM_SEED '{raw_seed}': must be an integer."
        ) from exc


def load_config(
    project_root: Path | None = None,
    load_env_file: bool = True,
) -> AppConfig:
    """Load and validate configuration from environment variables."""
    root = resolve_project_root(project_root)

    if load_env_file and load_dotenv is not None:
        env_path = root / ".env"
        if env_path.exists():
            load_dotenv(dotenv_path=env_path, override=False)

    raw_api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if raw_api_key in {"", "your_gemini_api_key_here"}:
        api_key: str | None = None
    else:
        api_key = raw_api_key

    log_level = os.getenv("SMARTSENSE_LOG_LEVEL", "INFO").upper().strip()
    data_mode = os.getenv("SMARTSENSE_DATA_MODE", "synthetic").lower().strip()
    gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    random_seed = _parse_random_seed(os.getenv("SMARTSENSE_RANDOM_SEED", "42"))

    return AppConfig(
        project_root=root,
        raw_data_dir=root / "data" / "raw",
        processed_data_dir=root / "data" / "processed",
        models_dir=root / "models",
        reports_dir=root / "reports",
        log_level=log_level,
        data_mode=data_mode,
        random_seed=random_seed,
        gemini_model=gemini_model,
        gemini_api_key=api_key,
    )
