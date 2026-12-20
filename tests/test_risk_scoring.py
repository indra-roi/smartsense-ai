"""Unit tests for supervised RandomForest fault-risk scoring and risk thresholds."""

from __future__ import annotations

import numpy as np
import pytest

from smartsense.data_generator import generate_synthetic_telemetry
from smartsense.exceptions import DataValidationError, ModelNotReadyError
from smartsense.features import FeatureEngineer
from smartsense.preprocessing import (
    TelemetryImputer,
    chronological_train_test_split,
    clean_structural_telemetry,
)
from smartsense.risk_scoring import (
    RISK_CATEGORIES,
    RiskThresholds,
    SupervisedFaultRiskModel,
    assign_risk_category,
    score_risk_batch,
)


def _prepare_train_test():
    df = generate_synthetic_telemetry(records_per_machine=600, seed=42)
    cleaned, _ = clean_structural_telemetry(df)
    train_df, test_df = chronological_train_test_split(cleaned, test_fraction=0.25)

    imputer = TelemetryImputer()
    train_imp = imputer.fit_transform(train_df)
    test_imp = imputer.transform(test_df)

    fe = FeatureEngineer()
    train_feat = fe.fit_transform(train_imp)
    test_feat = fe.transform(test_imp)

    return (
        fe.select_feature_matrix(train_feat),
        train_feat["is_anomaly"].to_numpy(),
        train_feat["timestamp"].argsort().to_numpy(),
        fe.select_feature_matrix(test_feat),
        test_feat["is_anomaly"].to_numpy(),
    )


def test_supervised_risk_model_trains_calibrates_and_predicts() -> None:
    X_train, y_train, order, X_test, _ = _prepare_train_test()

    model = SupervisedFaultRiskModel(n_estimators=80, calibrate=True, random_state=42)
    model.fit(X_train, y_train, chronological_order_index=order)

    scores = model.predict_risk_scores(X_test)
    preds = model.predict(X_test)
    importances = model.feature_importances()

    assert np.all((scores >= 0.0) & (scores <= 1.0))
    assert set(np.unique(preds)).issubset({0, 1})
    assert len(importances) == X_train.shape[1]
    assert pytest.approx(importances.sum(), abs=1e-4) == 1.0


def test_assign_risk_category_rules() -> None:
    thresholds = RiskThresholds()
    assert assign_risk_category(0.10, 0, 0.05, thresholds) == "Low"
    assert assign_risk_category(0.35, 0, 0.30, thresholds) == "Moderate"
    assert assign_risk_category(0.20, 1, 0.20, thresholds) == "Moderate"
    assert assign_risk_category(0.62, 1, 0.55, thresholds) == "High"
    assert assign_risk_category(0.85, 1, 0.88, thresholds) == "Critical"


def test_score_risk_batch_returns_valid_categories() -> None:
    batch = score_risk_batch(
        anomaly_flags=[0, 1, 1, 1],
        anomaly_scores=[0.1, 0.4, 0.7, 0.9],
        supervised_risk_scores=[0.05, 0.3, 0.65, 0.92],
    )
    assert list(batch["risk_category"]) == ["Low", "Moderate", "High", "Critical"]
    assert set(batch["risk_category"]).issubset(set(RISK_CATEGORIES))


def test_risk_validation_and_unfitted_errors() -> None:
    with pytest.raises(DataValidationError):
        RiskThresholds(anomaly_weight=0.5, supervised_weight=0.2)

    model = SupervisedFaultRiskModel()
    X_train, _, _, _, _ = _prepare_train_test()
    with pytest.raises(ModelNotReadyError):
        model.predict_risk_scores(X_train)
