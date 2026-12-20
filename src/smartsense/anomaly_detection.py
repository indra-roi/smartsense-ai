"""Unsupervised anomaly detection using Scikit-learn IsolationForest."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from smartsense.exceptions import DataValidationError, ModelNotReadyError
from smartsense.logging_config import get_logger

logger = get_logger("anomaly_detection")


def validate_feature_matrix(
    X: pd.DataFrame,
    expected_features: list[str] | None = None,
) -> pd.DataFrame:
    """Validate numerical feature matrix for training or inference."""
    if not isinstance(X, pd.DataFrame):
        raise DataValidationError(
            f"Expected feature matrix as pandas DataFrame, got {type(X).__name__}."
        )
    if X.empty:
        raise DataValidationError("Feature matrix is empty.")

    if expected_features is not None:
        missing = [col for col in expected_features if col not in X.columns]
        if missing:
            raise DataValidationError(
                f"Feature matrix missing expected columns: {missing}."
            )
        X_selected = X[expected_features]
    else:
        X_selected = X

    for col in X_selected.columns:
        if not pd.api.types.is_numeric_dtype(X_selected[col]):
            raise DataValidationError(
                f"Feature '{col}' must be numeric, got {X_selected[col].dtype}."
            )

    if X_selected.isna().any().any():
        raise DataValidationError("Feature matrix contains NaN values.")

    values = X_selected.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise DataValidationError("Feature matrix contains infinite values.")

    return X_selected


@dataclass
class UnsupervisedAnomalyDetector:
    """IsolationForest pipeline trained strictly on unlabeled numerical features.

    Contamination assumption: defaults to 0.12 (~12% anomalous frames across
    synthetic degradation and fault episodes). For real deployments, calibrate
    against domain-audited baseline telemetry.
    """

    contamination: float = 0.12
    n_estimators: int = 200
    random_state: int = 42
    feature_names: list[str] = field(default_factory=list)
    pipeline: Pipeline | None = None
    score_low_: float = 0.0
    score_high_: float = 1.0
    is_fitted: bool = False

    def __post_init__(self) -> None:
        if not (0.0 < self.contamination <= 0.5):
            raise DataValidationError(
                f"contamination must be in (0, 0.5], got {self.contamination}."
            )
        if self.n_estimators < 10:
            raise DataValidationError(
                f"n_estimators must be >= 10, got {self.n_estimators}."
            )

    def fit(self, X_train: pd.DataFrame) -> UnsupervisedAnomalyDetector:
        """Fit StandardScaler + IsolationForest on training features without labels."""
        X_clean = validate_feature_matrix(X_train)
        self.feature_names = list(X_clean.columns)

        self.pipeline = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "isolation_forest",
                    IsolationForest(
                        n_estimators=self.n_estimators,
                        contamination=self.contamination,
                        random_state=self.random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        self.pipeline.fit(X_clean)

        # Invert decision_function so higher values indicate greater abnormality.
        raw_train_scores = -self.pipeline.decision_function(X_clean)
        self.score_low_ = float(np.quantile(raw_train_scores, 0.02))
        self.score_high_ = float(np.quantile(raw_train_scores, 0.99))
        if self.score_high_ <= self.score_low_:
            self.score_high_ = self.score_low_ + 1.0

        self.is_fitted = True
        logger.info(
            "Fitted IsolationForest on %d samples x %d features (contamination=%.2f).",
            len(X_clean),
            len(self.feature_names),
            self.contamination,
        )
        return self

    def raw_anomaly_scores(self, X: pd.DataFrame) -> np.ndarray:
        """Return raw negated IsolationForest decision scores (higher = more anomalous)."""
        if not self.is_fitted or self.pipeline is None:
            raise ModelNotReadyError(
                "UnsupervisedAnomalyDetector must be fitted before scoring."
            )
        X_clean = validate_feature_matrix(X, expected_features=self.feature_names)
        return -self.pipeline.decision_function(X_clean)

    def score_anomalies(self, X: pd.DataFrame) -> np.ndarray:
        """Return normalized anomaly scores in [0, 1] scaled by training quantiles.

        Uses the 2nd and 99th percentiles of negated training decision_function
        scores so extreme training outliers do not compress normal score spread.
        """
        raw = self.raw_anomaly_scores(X)
        scaled = (raw - self.score_low_) / (self.score_high_ - self.score_low_)
        return np.clip(scaled, 0.0, 1.0)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict binary anomaly flags (1 = anomaly, 0 = normal)."""
        if not self.is_fitted or self.pipeline is None:
            raise ModelNotReadyError(
                "UnsupervisedAnomalyDetector must be fitted before prediction."
            )
        X_clean = validate_feature_matrix(X, expected_features=self.feature_names)
        raw_preds = self.pipeline.predict(X_clean)
        return np.where(raw_preds == -1, 1, 0).astype(int)
