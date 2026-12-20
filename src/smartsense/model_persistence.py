"""Joblib persistence and inference validation for SmartSense AI model bundles."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from smartsense.anomaly_detection import UnsupervisedAnomalyDetector
from smartsense.exceptions import DataValidationError, ModelNotReadyError, ModelPersistenceError
from smartsense.features import FeatureEngineer
from smartsense.logging_config import get_logger
from smartsense.preprocessing import TelemetryImputer
from smartsense.risk_scoring import (
    RiskThresholds,
    SupervisedFaultRiskModel,
    score_risk_batch,
)
from smartsense.validation import SENSOR_COLUMNS

logger = get_logger("model_persistence")


@dataclass
class ModelArtifactBundle:
    """Self-contained persisted artifact bundle for reproducible inference."""

    imputer: TelemetryImputer
    feature_engineer: FeatureEngineer
    anomaly_detector: UnsupervisedAnomalyDetector
    risk_classifier: SupervisedFaultRiskModel
    risk_thresholds: RiskThresholds
    feature_names: list[str]
    model_config: dict[str, Any]
    training_metadata: dict[str, Any]
    evaluation_metrics: dict[str, Any]
    saved_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def validate_bundle(self) -> None:
        """Verify all required artifacts are fitted and internally consistent."""
        if not self.imputer.is_fitted:
            raise ModelPersistenceError("Artifact imputer is not fitted.")
        if not self.feature_engineer.is_fitted:
            raise ModelPersistenceError("Artifact feature_engineer is not fitted.")
        if not self.anomaly_detector.is_fitted:
            raise ModelPersistenceError("Artifact anomaly_detector is not fitted.")
        if not self.risk_classifier.is_fitted:
            raise ModelPersistenceError("Artifact risk_classifier is not fitted.")
        if not self.feature_names:
            raise ModelPersistenceError("Artifact feature_names list is empty.")
        if (
            self.anomaly_detector.feature_names != self.feature_names
            or self.risk_classifier.feature_names != self.feature_names
        ):
            raise ModelPersistenceError(
                "Feature name mismatch across persisted models."
            )

    def predict_telemetry(self, raw_or_cleaned_df: pd.DataFrame) -> pd.DataFrame:
        """Validate input telemetry and generate anomaly & risk predictions.

        Callers evaluating historical train/test splits should pass each split
        separately so causal rolling features never span across split boundaries.
        """
        self.validate_bundle()

        if not isinstance(raw_or_cleaned_df, pd.DataFrame) or raw_or_cleaned_df.empty:
            raise DataValidationError(
                "Inference input must be a non-empty pandas DataFrame."
            )
        required = ("timestamp", "machine_id", *SENSOR_COLUMNS)
        missing = [c for c in required if c not in raw_or_cleaned_df.columns]
        if missing:
            raise DataValidationError(
                f"Inference input missing required columns: {missing}."
            )

        imputed = self.imputer.transform(raw_or_cleaned_df)
        engineered = self.feature_engineer.transform(imputed)
        X = self.feature_engineer.select_feature_matrix(engineered)

        if list(X.columns) != self.feature_names:
            raise ModelNotReadyError(
                "Engineered feature columns do not match persisted model schema."
            )

        anomaly_flags = self.anomaly_detector.predict(X)
        anomaly_scores = self.anomaly_detector.score_anomalies(X)
        supervised_scores = self.risk_classifier.predict_risk_scores(X)

        scored = score_risk_batch(
            anomaly_flags=anomaly_flags,
            anomaly_scores=anomaly_scores,
            supervised_risk_scores=supervised_scores,
            thresholds=self.risk_thresholds,
        )

        result = engineered.copy()
        for col in scored.columns:
            result[col] = scored[col].values
        return result


def save_model_bundle(bundle: ModelArtifactBundle, output_path: Path) -> Path:
    """Validate and serialize ModelArtifactBundle with joblib."""
    bundle.validate_bundle()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        joblib.dump(bundle, output_path)
    except Exception as exc:
        raise ModelPersistenceError(
            f"Failed to save model bundle to {output_path}: {exc}"
        ) from exc
    logger.info("Saved model artifact bundle to %s", output_path)
    return output_path


def load_model_bundle(bundle_path: Path) -> ModelArtifactBundle:
    """Load and validate a persisted ModelArtifactBundle from disk."""
    if not bundle_path.exists():
        raise ModelNotReadyError(
            f"Model artifact bundle not found at {bundle_path}. Run training pipeline first."
        )
    try:
        bundle = joblib.load(bundle_path)
    except Exception as exc:
        raise ModelPersistenceError(
            f"Failed to load model bundle from {bundle_path}: {exc}"
        ) from exc

    if not isinstance(bundle, ModelArtifactBundle):
        raise ModelPersistenceError(
            f"Loaded object is not a ModelArtifactBundle: {type(bundle).__name__}."
        )
    bundle.validate_bundle()
    return bundle
