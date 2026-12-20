"""Unit tests for preprocessing, quality reporting, chronological splitting, and imputation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from smartsense.data_generator import generate_synthetic_telemetry
from smartsense.exceptions import PreprocessingError
from smartsense.preprocessing import (
    TelemetryImputer,
    chronological_train_test_split,
    clean_structural_telemetry,
    save_data_quality_report,
)


def test_clean_structural_telemetry_sorts_deduplicates_and_nulls_corrupt_values() -> None:
    df = generate_synthetic_telemetry(records_per_machine=120, seed=11)
    # Shuffle rows, inject duplicate, inject out-of-range value, and unparseable timestamp.
    corrupted = df.sample(frac=1.0, random_state=11).reset_index(drop=True)
    corrupted["timestamp"] = corrupted["timestamp"].astype(object)
    corrupted.loc[0, "temperature"] = 500.0
    corrupted.loc[1, "timestamp"] = "bad-timestamp"
    corrupted = pd.concat([corrupted, corrupted.iloc[[2]]], ignore_index=True)

    cleaned, summary = clean_structural_telemetry(corrupted)

    assert summary.duplicate_records >= 1
    assert summary.total_invalid_readings >= 1
    assert summary.unparseable_timestamps == 1
    assert len(cleaned) < len(corrupted)
    assert cleaned.duplicated(subset=["machine_id", "timestamp"]).sum() == 0
    assert cleaned["timestamp"].is_monotonic_increasing or (
        cleaned.groupby("machine_id")["timestamp"]
        .apply(lambda s: s.is_monotonic_increasing)
        .all()
    )


def test_chronological_split_preserves_temporal_order_and_episodes() -> None:
    df = generate_synthetic_telemetry(records_per_machine=500, seed=42)
    cleaned, _ = clean_structural_telemetry(df)

    train_df, test_df = chronological_train_test_split(cleaned, test_fraction=0.25)

    assert len(train_df) + len(test_df) == len(cleaned)
    for machine_id in cleaned["machine_id"].unique():
        tr_m = train_df[train_df["machine_id"] == machine_id]
        te_m = test_df[test_df["machine_id"] == machine_id]
        assert tr_m["timestamp"].max() < te_m["timestamp"].min()

        tr_eps = set(tr_m["fault_episode_id"].unique()) - {"NONE"}
        te_eps = set(te_m["fault_episode_id"].unique()) - {"NONE"}
        assert tr_eps.isdisjoint(te_eps)


def test_imputer_fits_only_on_train_without_test_leakage() -> None:
    df = generate_synthetic_telemetry(records_per_machine=120, seed=5)
    cleaned, _ = clean_structural_telemetry(df)
    train_df, test_df = chronological_train_test_split(cleaned, test_fraction=0.25)

    # Set extreme values in test_df and inject NaN at first test row so ffill cannot fill it.
    test_df = test_df.copy()
    test_df["temperature"] = 120.0
    first_idx = test_df.index[0]
    test_df.loc[first_idx, "temperature"] = np.nan

    imputer = TelemetryImputer(ffill_limit=2)
    imputer.fit(train_df)
    transformed_test = imputer.transform(test_df)

    first_machine = str(test_df.loc[first_idx, "machine_id"])
    expected_median = imputer.machine_medians[first_machine]["temperature"]
    assert transformed_test["temperature"].isna().sum() == 0
    assert pytest.approx(transformed_test.iloc[0]["temperature"]) == expected_median
    assert expected_median < 100.0


def test_imputer_raises_before_fit() -> None:
    df = generate_synthetic_telemetry(records_per_machine=100, seed=1)
    imputer = TelemetryImputer()
    with pytest.raises(PreprocessingError, match="must be fitted"):
        imputer.transform(df)


def test_save_data_quality_report_writes_valid_json(tmp_path: Path) -> None:
    df = generate_synthetic_telemetry(records_per_machine=100, seed=1)
    _, summary = clean_structural_telemetry(df)
    out = save_data_quality_report(summary, tmp_path / "dq.json")
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["total_rows"] == len(df)
    assert loaded["validation_passed"] is True
