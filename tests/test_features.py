"""Unit tests for causal feature engineering and data-leakage prevention."""

from __future__ import annotations

import pandas as pd
import pytest

from smartsense.data_generator import generate_synthetic_telemetry
from smartsense.exceptions import FeatureEngineeringError
from smartsense.features import DOMAIN_RATIO_DOCS, FeatureEngineer
from smartsense.preprocessing import chronological_train_test_split, clean_structural_telemetry


def test_feature_engineering_adds_expected_columns_and_excludes_labels() -> None:
    df = generate_synthetic_telemetry(records_per_machine=200, seed=42)
    cleaned, _ = clean_structural_telemetry(df)
    train_df, test_df = chronological_train_test_split(cleaned, test_fraction=0.25)

    fe = FeatureEngineer(short_window=5, long_window=15)
    train_feat = fe.fit_transform(train_df)
    test_feat = fe.transform(test_df)

    X_train = fe.select_feature_matrix(train_feat)
    X_test = fe.select_feature_matrix(test_feat)

    assert not X_train.isna().any().any()
    assert not X_test.isna().any().any()
    for forbidden in (
        "timestamp",
        "machine_id",
        "operating_state",
        "fault_type",
        "fault_episode_id",
        "is_anomaly",
        "data_source",
    ):
        assert forbidden not in fe.feature_columns

    for ratio_name in DOMAIN_RATIO_DOCS:
        assert ratio_name in X_train.columns


def test_rolling_features_have_no_future_data_leakage() -> None:
    df = generate_synthetic_telemetry(records_per_machine=150, seed=9)
    cleaned, _ = clean_structural_telemetry(df)
    m1 = cleaned[cleaned["machine_id"] == "MCH-01"].reset_index(drop=True)

    fe = FeatureEngineer(short_window=5, long_window=15)
    fe.fit(m1.iloc[:80])

    original_feats = fe.transform(m1)

    # Perturb future rows after index 50 dramatically.
    perturbed = m1.copy()
    perturbed.loc[51:, "temperature"] = 135.0
    perturbed.loc[51:, "vibration"] = 25.0
    perturbed_feats = fe.transform(perturbed)

    # All engineered features up to and including row 50 must remain identical.
    pd.testing.assert_frame_equal(
        original_feats.loc[:50, fe.feature_columns],
        perturbed_feats.loc[:50, fe.feature_columns],
    )


def test_baseline_statistics_ignore_test_data() -> None:
    df = generate_synthetic_telemetry(records_per_machine=200, seed=12)
    cleaned, _ = clean_structural_telemetry(df)
    train_df, test_df = chronological_train_test_split(cleaned, test_fraction=0.25)

    fe = FeatureEngineer()
    fe.fit(train_df)
    baselines_before = {
        k: dict(v["temperature"]) for k, v in fe.machine_baselines.items()
    }

    altered_test = test_df.copy()
    altered_test["temperature"] = 138.0
    _ = fe.transform(altered_test)

    baselines_after = {
        k: dict(v["temperature"]) for k, v in fe.machine_baselines.items()
    }
    assert baselines_before == baselines_after


def test_feature_engineer_validation_errors() -> None:
    with pytest.raises(FeatureEngineeringError):
        FeatureEngineer(short_window=1, long_window=10)

    fe = FeatureEngineer()
    df = generate_synthetic_telemetry(records_per_machine=100, seed=1)
    with pytest.raises(FeatureEngineeringError, match="must be fitted"):
        fe.transform(df)
