"""Unit tests for telemetry schema and quality validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from smartsense.data_generator import generate_synthetic_telemetry
from smartsense.exceptions import DataValidationError
from smartsense.validation import (
    REQUIRED_COLUMNS,
    inspect_data_quality,
    validate_schema,
    validate_telemetry_dataframe,
)


def _sample_df() -> pd.DataFrame:
    return generate_synthetic_telemetry(records_per_machine=150, seed=7)


def test_validate_schema_rejects_empty_df() -> None:
    empty_df = pd.DataFrame(columns=list(REQUIRED_COLUMNS))
    with pytest.raises(DataValidationError, match="empty"):
        validate_schema(empty_df)


def test_validate_schema_rejects_missing_columns() -> None:
    df = _sample_df().drop(columns=["vibration"])
    with pytest.raises(DataValidationError, match="Missing required telemetry columns"):
        validate_schema(df)


def test_validate_rejects_non_synthetic_data_source() -> None:
    df = _sample_df()
    df.loc[0, "data_source"] = "real"
    with pytest.raises(DataValidationError, match="synthetic"):
        validate_telemetry_dataframe(df, require_synthetic_source=True)


def test_validate_rejects_invalid_anomaly_label() -> None:
    df = _sample_df()
    df.loc[0, "is_anomaly"] = 2
    with pytest.raises(DataValidationError, match="is_anomaly"):
        validate_telemetry_dataframe(df)


def test_validate_rejects_out_of_range_sensor_in_strict_mode() -> None:
    df = _sample_df()
    df.loc[5, "temperature"] = 999.0
    with pytest.raises(DataValidationError, match="strict validation"):
        validate_telemetry_dataframe(df, strict_ranges=True)


def test_inspect_data_quality_counts_issues_accurately() -> None:
    df = _sample_df()
    df.loc[0, "temperature"] = np.nan
    df.loc[1, "pressure"] = -5.0
    df = pd.concat([df, df.iloc[[2]]], ignore_index=True)

    summary = inspect_data_quality(df)
    assert summary.total_missing_values == 1
    assert summary.invalid_readings_by_sensor["pressure"] == 1
    assert summary.duplicate_records == 1
    assert summary.validation_passed is False
