"""Unit tests for unsupervised IsolationForest anomaly detection."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from smartsense.anomaly_detection import UnsupervisedAnomalyDetector, validate_feature_matrix
from smartsense.data_generator import generate_synthetic_telemetry
from smartsense.exceptions import DataValidationError, ModelNotReadyError
from smartsense.features import FeatureEngineer
from smartsense.model_evaluation import evaluate_binary_predictions
from smartsense.preprocessing import (
    TelemetryImputer,
    chronological_train_test_split,
    clean_structural_telemetry,
)


def _prepare_train_test_features():
    df = generate_synthetic_telemetry(records_per_machine=600, seed=42)
    cleaned, _ = clean_structural_telemetry(df)
    train_df, test_df = chronological_train_test_split(cleaned, test_fraction=0.25)

    imputer = TelemetryImputer()
    train_imp = imputer.fit_transform(train_df)
    test_imp = imputer.transform(test_df)

    fe = FeatureEngineer()
    train_feat = fe.fit_transform(train_imp)
    test_feat = fe.transform(test_imp)

    X_train = fe.select_feature_matrix(train_feat)
    X_test = fe.select_feature_matrix(test_feat)
    return X_train, X_test, test_feat["is_anomaly"].to_numpy()


def test_isolation_forest_fits_and_scores_valid_ranges() -> None:
    X_train, X_test, y_test = _prepare_train_test_features()

    detector = UnsupervisedAnomalyDetector(contamination=0.12, n_estimators=100, random_state=42)
    detector.fit(X_train)

    preds = detector.predict(X_test)
    scores = detector.score_anomalies(X_test)

    assert set(np.unique(preds)).issubset({0, 1})
    assert np.all((scores >= 0.0) & (scores <= 1.0))

    metrics = evaluate_binary_predictions(y_test, preds, y_score=scores, model_name="IsolationForest")
    assert 0.0 <= metrics["f1_score"] <= 1.0
    assert metrics["support_total"] == len(y_test)


def test_detector_rejects_unfitted_calls() -> None:
    detector = UnsupervisedAnomalyDetector()
    X_dummy = pd.DataFrame({"a": [1.0, 2.0]})
    with pytest.raises(ModelNotReadyError):
        detector.predict(X_dummy)
    with pytest.raises(ModelNotReadyError):
        detector.score_anomalies(X_dummy)


def test_validate_feature_matrix_rejects_nan_and_schema_mismatch() -> None:
    df = pd.DataFrame({"f1": [1.0, np.nan], "f2": [3.0, 4.0]})
    with pytest.raises(DataValidationError, match="NaN"):
        validate_feature_matrix(df)

    clean_df = pd.DataFrame({"f1": [1.0, 2.0]})
    with pytest.raises(DataValidationError, match="missing expected columns"):
        validate_feature_matrix(clean_df, expected_features=["f1", "f2"])
