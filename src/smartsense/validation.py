"""Schema, range, and data-quality validation for SmartSense AI telemetry."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from smartsense.exceptions import DataValidationError

SENSOR_COLUMNS: tuple[str, ...] = (
    "temperature",
    "vibration",
    "pressure",
    "rpm",
    "motor_current",
)

SENSOR_UNITS: dict[str, str] = {
    "temperature": "°C",
    "vibration": "mm/s",
    "pressure": "bar",
    "rpm": "RPM",
    "motor_current": "A",
}

METADATA_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "machine_id",
    "operating_state",
    "fault_type",
    "fault_episode_id",
    "is_anomaly",
    "data_source",
)

REQUIRED_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "machine_id",
    *SENSOR_COLUMNS,
    "operating_state",
    "fault_type",
    "fault_episode_id",
    "is_anomaly",
    "data_source",
)

# Plausible synthetic simulation bounds — NOT real industrial OEM safety limits.
SIMULATION_SENSOR_RANGES: dict[str, tuple[float, float]] = {
    "temperature": (10.0, 140.0),
    "vibration": (0.05, 30.0),
    "pressure": (0.5, 16.0),
    "rpm": (0.0, 4500.0),
    "motor_current": (0.5, 95.0),
}

VALID_OPERATING_STATES: frozenset[str] = frozenset(
    {
        "normal",
        "startup",
        "idle",
        "heavy_load",
        "gradual_degradation",
        "fault_episode",
    }
)

VALID_FAULT_TYPES: frozenset[str] = frozenset(
    {
        "none",
        "gradual_degradation",
        "temperature_abnormality",
        "excessive_vibration",
        "pressure_instability",
        "rpm_irregularity",
        "motor_current_abnormality",
        "combined_abnormality",
    }
)


@dataclass(slots=True)
class DataQualitySummary:
    """Structured summary of telemetry data quality findings."""

    total_rows: int
    machine_count: int
    missing_values_by_column: dict[str, int] = field(default_factory=dict)
    total_missing_values: int = 0
    duplicate_records: int = 0
    unparseable_timestamps: int = 0
    invalid_readings_by_sensor: dict[str, int] = field(default_factory=dict)
    total_invalid_readings: int = 0
    validation_passed: bool = True
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert summary into a JSON-serializable dictionary."""
        return {
            "total_rows": self.total_rows,
            "machine_count": self.machine_count,
            "missing_values_by_column": dict(self.missing_values_by_column),
            "total_missing_values": self.total_missing_values,
            "duplicate_records": self.duplicate_records,
            "unparseable_timestamps": self.unparseable_timestamps,
            "invalid_readings_by_sensor": dict(self.invalid_readings_by_sensor),
            "total_invalid_readings": self.total_invalid_readings,
            "validation_passed": self.validation_passed,
            "issues": list(self.issues),
        }


def validate_schema(
    df: pd.DataFrame,
    required_columns: tuple[str, ...] = REQUIRED_COLUMNS,
) -> None:
    """Ensure the DataFrame is non-empty and contains all required columns."""
    if not isinstance(df, pd.DataFrame):
        raise DataValidationError(
            f"Expected a pandas DataFrame, received {type(df).__name__}."
        )
    if df.empty:
        raise DataValidationError("Telemetry DataFrame is empty.")

    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        raise DataValidationError(
            f"Missing required telemetry columns: {missing_cols}."
        )


def validate_sensor_types(df: pd.DataFrame) -> None:
    """Validate that all sensor columns can be interpreted as finite numbers."""
    for sensor in SENSOR_COLUMNS:
        series = df[sensor]
        if not pd.api.types.is_numeric_dtype(series):
            raise DataValidationError(
                f"Sensor column '{sensor}' must be numeric, got {series.dtype}."
            )
        if np.isinf(series.dropna().to_numpy(dtype=float)).any():
            raise DataValidationError(
                f"Sensor column '{sensor}' contains infinite values."
            )


def inspect_data_quality(df: pd.DataFrame) -> DataQualitySummary:
    """Inspect missing values, duplicates, timestamps, and out-of-range readings."""
    validate_schema(df)

    missing_by_col = {col: int(df[col].isna().sum()) for col in df.columns}
    total_missing = int(sum(missing_by_col.values()))

    parsed_ts = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    unparseable_ts = int(parsed_ts.isna().sum())

    duplicate_count = int(df.duplicated(subset=["machine_id", "timestamp"]).sum())

    invalid_by_sensor: dict[str, int] = {}
    for sensor, (low, high) in SIMULATION_SENSOR_RANGES.items():
        numeric_vals = pd.to_numeric(df[sensor], errors="coerce")
        # Non-null values that fail numeric coercion or fall outside bounds are invalid.
        non_null_mask = df[sensor].notna()
        out_of_bounds = non_null_mask & (
            numeric_vals.isna() | (numeric_vals < low) | (numeric_vals > high)
        )
        invalid_by_sensor[sensor] = int(out_of_bounds.sum())

    total_invalid = int(sum(invalid_by_sensor.values()))
    issues: list[str] = []
    if total_missing > 0:
        issues.append(f"Detected {total_missing} missing values across columns.")
    if duplicate_count > 0:
        issues.append(f"Detected {duplicate_count} duplicate (machine_id, timestamp) rows.")
    if unparseable_ts > 0:
        issues.append(f"Detected {unparseable_ts} unparseable timestamps.")
    if total_invalid > 0:
        issues.append(f"Detected {total_invalid} out-of-range or corrupt sensor readings.")

    machine_count = int(df["machine_id"].dropna().nunique())

    return DataQualitySummary(
        total_rows=int(len(df)),
        machine_count=machine_count,
        missing_values_by_column=missing_by_col,
        total_missing_values=total_missing,
        duplicate_records=duplicate_count,
        unparseable_timestamps=unparseable_ts,
        invalid_readings_by_sensor=invalid_by_sensor,
        total_invalid_readings=total_invalid,
        validation_passed=(len(issues) == 0),
        issues=issues,
    )


def validate_telemetry_dataframe(
    df: pd.DataFrame,
    strict_ranges: bool = True,
    require_synthetic_source: bool = True,
) -> DataQualitySummary:
    """Run full schema, label, provenance, and simulation range validation."""
    validate_schema(df)
    validate_sensor_types(df)

    if require_synthetic_source:
        sources = set(df["data_source"].dropna().astype(str).unique())
        if sources != {"synthetic"}:
            raise DataValidationError(
                f"Expected data_source to be strictly {{'synthetic'}}, found {sorted(sources)}."
            )

    invalid_states = set(df["operating_state"].dropna().astype(str).unique()) - VALID_OPERATING_STATES
    if invalid_states:
        raise DataValidationError(
            f"Invalid operating_state values found: {sorted(invalid_states)}."
        )

    invalid_faults = set(df["fault_type"].dropna().astype(str).unique()) - VALID_FAULT_TYPES
    if invalid_faults:
        raise DataValidationError(
            f"Invalid fault_type values found: {sorted(invalid_faults)}."
        )

    anomaly_vals = set(df["is_anomaly"].dropna().unique())
    if not anomaly_vals.issubset({0, 1}):
        raise DataValidationError(
            f"is_anomaly must contain only 0 and 1, found {sorted(anomaly_vals)}."
        )

    summary = inspect_data_quality(df)

    if strict_ranges and not summary.validation_passed:
        raise DataValidationError(
            "Telemetry failed strict validation: " + "; ".join(summary.issues)
        )

    return summary
