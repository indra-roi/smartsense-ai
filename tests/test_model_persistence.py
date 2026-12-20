"""Unit tests for Joblib model persistence and end-to-end inference validation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from smartsense.anomaly_detection import UnsupervisedAnomalyDetector
from smartsense.data_generator import generate_synthetic_telemetry
from smartsense.exceptions import DataValidationError, ModelNotReadyError
from smartsense.features import FeatureEngineer
from smartsense.model_persistence import (
    ModelArtifactBundle,
    load_model_bundle,
    save_model_bundle,
)
from smartsense.preprocessing import (
    TelemetryImputer,
    chronological_train_test_split,
    clean_structural_telemetry,
)
from smartsense.risk_scoring import RiskThresholds, SupervisedFaultRiskModel


def _build_bundle() -> tuple[ModelArtifactBundle, pd.DataFrame]:
    df = generate_synthetic_telemetry(records_per_machine=400, seed=42)
    cleaned, _ = clean_structural_telemetry(df)
    train_df, test_df = chronological_train_test_split(cleaned, test_fraction=0.25)

    imputer = TelemetryImputer()
    train_imp = imputer.fit_transform(train_df)

    fe = FeatureEngineer()
    train_feat = fe.fit_transform(train_imp)
    X_train = fe.select_feature_matrix(train_feat)
    y_train = train_feat["is_anomaly"].to_numpy()
    order = train_feat["timestamp"].argsort().to_numpy()

    detector = UnsupervisedAnomalyDetector(n_estimators=50, random_state=42).fit(X_train)
    classifier = SupervisedFaultRiskModel(n_estimators=50, random_state=42).fit(
        X_train, y_train, chronological_order_index=order
    )

    bundle = ModelArtifactBundle(
        imputer=imputer,
        feature_engineer=fe,
        anomaly_detector=detector,
        risk_classifier=classifier,
        risk_thresholds=RiskThresholds(),
        feature_names=fe.feature_columns,
        model_config={"contamination": 0.12},
        training_metadata={"train_rows": len(train_df), "data_source": "synthetic"},
        evaluation_metrics={},
    )
    return bundle, test_df


def test_save_and_load_bundle_roundtrip_predictions(tmp_path: Path) -> None:
    bundle, test_df = _build_bundle()
    model_path = tmp_path / "bundle.joblib"
    save_model_bundle(bundle, model_path)

    reloaded = load_model_bundle(model_path)
    orig_preds = bundle.predict_telemetry(test_df)
    reloaded_preds = reloaded.predict_telemetry(test_df)

    pd.testing.assert_frame_equal(
        orig_preds[["anomaly_flag", "anomaly_score", "supervised_risk_score", "risk_category"]],
        reloaded_preds[["anomaly_flag", "anomaly_score", "supervised_risk_score", "risk_category"]],
    )


def test_load_missing_bundle_raises_model_not_ready(tmp_path: Path) -> None:
    with pytest.raises(ModelNotReadyError):
        load_model_bundle(tmp_path / "does_not_exist.joblib")


def test_predict_telemetry_rejects_invalid_input(tmp_path: Path) -> None:
    bundle, test_df = _build_bundle()
    with pytest.raises(DataValidationError):
        bundle.predict_telemetry(test_df.drop(columns=["temperature"]))
