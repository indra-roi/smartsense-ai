"""Data cleaning, quality reporting, chronological splitting, and imputation."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np
import pandas as pd

from smartsense.exceptions import DataValidationError, PreprocessingError
from smartsense.logging_config import get_logger
from smartsense.validation import (
    SENSOR_COLUMNS,
    SIMULATION_SENSOR_RANGES,
    DataQualitySummary,
    inspect_data_quality,
    validate_schema,
)

logger = get_logger("preprocessing")


def clean_structural_telemetry(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, DataQualitySummary]:
    """Validate schema, capture quality findings, parse timestamps, sort, and clean.

    Out-of-range sensor readings are coerced to NaN so they can be imputed
    without leaking test statistics during training/inference.
    """
    try:
        validate_schema(df)
        quality_summary = inspect_data_quality(df)
    except DataValidationError as exc:
        raise PreprocessingError(f"Schema validation failed: {exc}") from exc

    cleaned = df.copy()
    cleaned["timestamp"] = pd.to_datetime(
        cleaned["timestamp"], errors="coerce", utc=True
    )
    cleaned = cleaned.dropna(subset=["timestamp", "machine_id"]).copy()
    if cleaned.empty:
        raise PreprocessingError(
            "No valid rows remained after removing missing timestamps or machine_ids."
        )

    cleaned["machine_id"] = cleaned["machine_id"].astype(str)
    cleaned = cleaned.sort_values(["machine_id", "timestamp"], kind="mergesort")
    cleaned = cleaned.drop_duplicates(
        subset=["machine_id", "timestamp"], keep="first"
    ).reset_index(drop=True)

    for sensor in SENSOR_COLUMNS:
        low, high = SIMULATION_SENSOR_RANGES[sensor]
        numeric = pd.to_numeric(cleaned[sensor], errors="coerce").astype(float)
        invalid_mask = (numeric < low) | (numeric > high) | np.isinf(numeric)
        if invalid_mask.any():
            numeric = numeric.mask(invalid_mask, np.nan)
        cleaned[sensor] = numeric

    logger.info(
        "Cleaned telemetry: %d rows retained (%d duplicates removed, %d invalid sensor values nulled).",
        len(cleaned),
        quality_summary.duplicate_records,
        quality_summary.total_invalid_readings,
    )
    return cleaned, quality_summary


def chronological_train_test_split(
    df: pd.DataFrame,
    test_fraction: float = 0.25,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split telemetry chronologically per machine without splitting fault episodes.

    All test observations for each machine occur strictly after that machine's
    training observations, and boundary adjustments keep intact any active
    fault_episode_id.
    """
    if df.empty:
        raise PreprocessingError("Cannot split an empty DataFrame.")
    if not (0.05 <= test_fraction <= 0.5):
        raise PreprocessingError(
            f"test_fraction must be between 0.05 and 0.5, got {test_fraction}."
        )
    if "timestamp" not in df.columns or "machine_id" not in df.columns:
        raise PreprocessingError("DataFrame must contain 'machine_id' and 'timestamp'.")

    ordered = df.sort_values(["machine_id", "timestamp"], kind="mergesort").reset_index(
        drop=True
    )

    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for machine_id, machine_df in ordered.groupby("machine_id", sort=True):
        m_df = machine_df.reset_index(drop=True)
        n_rows = len(m_df)
        if n_rows < 20:
            raise PreprocessingError(
                f"Machine '{machine_id}' has only {n_rows} rows; at least 20 required for splitting."
            )

        cut_idx = int(round(n_rows * (1.0 - test_fraction)))
        cut_idx = max(1, min(n_rows - 1, cut_idx))

        if "fault_episode_id" in m_df.columns:
            ep_before = str(m_df.loc[cut_idx - 1, "fault_episode_id"])
            ep_at = str(m_df.loc[cut_idx, "fault_episode_id"])
            if ep_at != "NONE" and ep_at == ep_before:
                # Move split forward past the active episode if test still keeps >=1 row,
                # otherwise move backward to the start of the active episode.
                forward_idx = cut_idx
                while (
                    forward_idx < n_rows
                    and str(m_df.loc[forward_idx, "fault_episode_id"]) == ep_at
                ):
                    forward_idx += 1
                if forward_idx < n_rows:
                    cut_idx = forward_idx
                else:
                    backward_idx = cut_idx - 1
                    while (
                        backward_idx > 0
                        and str(m_df.loc[backward_idx - 1, "fault_episode_id"]) == ep_at
                    ):
                        backward_idx -= 1
                    cut_idx = max(1, backward_idx)

        train_parts.append(m_df.iloc[:cut_idx].copy())
        test_parts.append(m_df.iloc[cut_idx:].copy())

    train_df = pd.concat(train_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)
    return train_df, test_df


@dataclass
class TelemetryImputer:
    """Leak-free sensor imputer fitted strictly on training telemetry."""

    ffill_limit: int = 3
    machine_medians: dict[str, dict[str, float]] = field(default_factory=dict)
    global_medians: dict[str, float] = field(default_factory=dict)
    is_fitted: bool = False

    def fit(self, train_df: pd.DataFrame) -> TelemetryImputer:
        """Learn per-machine and global training medians from training data only."""
        if train_df.empty:
            raise PreprocessingError("Cannot fit TelemetryImputer on empty DataFrame.")

        self.global_medians = {}
        for sensor in SENSOR_COLUMNS:
            median_val = float(train_df[sensor].median(skipna=True))
            if np.isnan(median_val):
                low, high = SIMULATION_SENSOR_RANGES[sensor]
                median_val = float((low + high) / 2.0)
            self.global_medians[sensor] = median_val

        self.machine_medians = {}
        for machine_id, m_df in train_df.groupby("machine_id", sort=True):
            per_sensor: dict[str, float] = {}
            for sensor in SENSOR_COLUMNS:
                val = float(m_df[sensor].median(skipna=True))
                if np.isnan(val):
                    val = self.global_medians[sensor]
                per_sensor[sensor] = val
            self.machine_medians[str(machine_id)] = per_sensor

        self.is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply causal forward-fill and training-fitted median fallback."""
        if not self.is_fitted:
            raise PreprocessingError(
                "TelemetryImputer must be fitted on training data before calling transform()."
            )
        if df.empty:
            raise PreprocessingError("Cannot transform an empty DataFrame.")

        transformed = df.sort_values(["machine_id", "timestamp"], kind="mergesort").copy()

        # Causal forward-fill within each machine (never uses future observations).
        for sensor in SENSOR_COLUMNS:
            if self.ffill_limit > 0:
                transformed[sensor] = transformed.groupby("machine_id", sort=False)[
                    sensor
                ].ffill(limit=self.ffill_limit)

        # Fill any remaining gaps with training-fitted machine medians (no refitting).
        for machine_id, idx in transformed.groupby("machine_id", sort=False).groups.items():
            medians = self.machine_medians.get(str(machine_id), self.global_medians)
            for sensor in SENSOR_COLUMNS:
                if transformed.loc[idx, sensor].isna().any():
                    transformed.loc[idx, sensor] = transformed.loc[idx, sensor].fillna(
                        medians[sensor]
                    )

        return transformed.reset_index(drop=True)

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """Fit on training data and return transformed training DataFrame."""
        return self.fit(train_df).transform(train_df)


def save_data_quality_report(
    summary: DataQualitySummary,
    output_path: Path,
) -> Path:
    """Persist data-quality findings as formatted JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(summary.to_dict(), fh, indent=2)
    logger.info("Saved data quality report to %s", output_path)
    return output_path
