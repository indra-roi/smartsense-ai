"""Supervised fault-risk classification and transparent inspection-prioritisation scoring."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator

from smartsense.anomaly_detection import validate_feature_matrix
from smartsense.exceptions import DataValidationError, ModelNotReadyError
from smartsense.logging_config import get_logger

logger = get_logger("risk_scoring")

RISK_CATEGORIES: tuple[str, ...] = ("Low", "Moderate", "High", "Critical")


@dataclass(frozen=True, slots=True)
class RiskThresholds:
    """Transparent thresholds for combining anomaly & supervised risk scores.

    These rules define an inspection-prioritisation indicator, NOT a confirmed
    equipment failure diagnosis.
    """

    anomaly_weight: float = 0.40
    supervised_weight: float = 0.60
    moderate_cutoff: float = 0.30
    high_cutoff: float = 0.55
    critical_cutoff: float = 0.78
    critical_supervised_override: float = 0.80

    def __post_init__(self) -> None:
        if not np.isclose(self.anomaly_weight + self.supervised_weight, 1.0):
            raise DataValidationError(
                "anomaly_weight + supervised_weight must equal 1.0."
            )
        if not (0.0 < self.moderate_cutoff < self.high_cutoff < self.critical_cutoff < 1.0):
            raise DataValidationError(
                "Thresholds must satisfy 0 < moderate < high < critical < 1."
            )

    def to_dict(self) -> dict[str, float]:
        """Return threshold configuration as a dictionary."""
        return {
            "anomaly_weight": self.anomaly_weight,
            "supervised_weight": self.supervised_weight,
            "moderate_cutoff": self.moderate_cutoff,
            "high_cutoff": self.high_cutoff,
            "critical_cutoff": self.critical_cutoff,
            "critical_supervised_override": self.critical_supervised_override,
        }


@dataclass
class SupervisedFaultRiskModel:
    """RandomForestClassifier trained chronologically on synthetic fault-risk labels.

    Outputs an experimental risk score in [0, 1]. Because training uses synthetic
    fault episodes, scores must not be presented as confirmed real-world failure
    probabilities.
    """

    n_estimators: int = 200
    max_depth: int = 12
    min_samples_leaf: int = 5
    calibrate: bool = True
    calibration_fraction: float = 0.20
    random_state: int = 42
    feature_names: list[str] = field(default_factory=list)
    base_estimator: RandomForestClassifier | None = None
    calibrated_estimator: CalibratedClassifierCV | None = None
    is_calibrated: bool = False
    is_fitted: bool = False

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series | np.ndarray,
        chronological_order_index: pd.Index | None = None,
    ) -> SupervisedFaultRiskModel:
        """Fit RandomForestClassifier and optionally calibrate on training-only holdout.

        Uses balanced_subsample class weights to handle fault-class imbalance and,
        when calibration is enabled, fits sigmoid calibration on the chronologically
        latest 20% of the training split via FrozenEstimator.
        """
        X_clean = validate_feature_matrix(X_train)
        y_arr = np.asarray(y_train, dtype=int)

        if len(y_arr) != len(X_clean):
            raise DataValidationError(
                f"X_train ({len(X_clean)}) and y_train ({len(y_arr)}) length mismatch."
            )
        unique_classes = set(np.unique(y_arr).tolist())
        if not unique_classes.issubset({0, 1}) or len(unique_classes) < 2:
            raise DataValidationError(
                f"y_train must contain both classes 0 and 1, found {sorted(unique_classes)}."
            )

        self.feature_names = list(X_clean.columns)
        rf = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            class_weight="balanced_subsample",
            random_state=self.random_state,
            n_jobs=-1,
        )

        # Preserve chronological order inside training when splitting a calibration slice.
        if chronological_order_index is not None:
            order = np.asarray(chronological_order_index)
        else:
            order = np.arange(len(X_clean))

        n_samples = len(X_clean)
        split_idx = int(round(n_samples * (1.0 - self.calibration_fraction)))
        use_calibration = (
            self.calibrate
            and n_samples >= 100
            and 50 <= split_idx < n_samples - 20
        )

        if use_calibration:
            fit_pos = order[:split_idx]
            cal_pos = order[split_idx:]
            y_fit = y_arr[fit_pos]
            y_cal = y_arr[cal_pos]

            if len(np.unique(y_fit)) == 2 and len(np.unique(y_cal)) == 2:
                rf.fit(X_clean.iloc[fit_pos], y_fit)
                calibrator = CalibratedClassifierCV(
                    estimator=FrozenEstimator(rf),
                    method="sigmoid",
                )
                calibrator.fit(X_clean.iloc[cal_pos], y_cal)
                self.base_estimator = rf
                self.calibrated_estimator = calibrator
                self.is_calibrated = True
                self.is_fitted = True
                logger.info(
                    "Fitted calibrated RandomForestClassifier (fit=%d, cal=%d).",
                    len(fit_pos),
                    len(cal_pos),
                )
                return self

        # Fallback: train directly on all training samples when calibration slice lacks both classes.
        rf.fit(X_clean, y_arr)
        self.base_estimator = rf
        self.calibrated_estimator = None
        self.is_calibrated = False
        self.is_fitted = True
        logger.info("Fitted uncalibrated RandomForestClassifier on %d samples.", n_samples)
        return self

    def predict_risk_scores(self, X: pd.DataFrame) -> np.ndarray:
        """Return synthetic fault-risk scores in [0, 1]."""
        if not self.is_fitted or self.base_estimator is None:
            raise ModelNotReadyError(
                "SupervisedFaultRiskModel must be fitted before scoring."
            )
        X_clean = validate_feature_matrix(X, expected_features=self.feature_names)
        estimator = (
            self.calibrated_estimator
            if self.is_calibrated and self.calibrated_estimator is not None
            else self.base_estimator
        )
        probs = estimator.predict_proba(X_clean)[:, 1]
        return np.clip(probs.astype(float), 0.0, 1.0)

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """Predict binary synthetic fault-risk flags at the given threshold."""
        if not (0.0 < threshold < 1.0):
            raise DataValidationError(f"threshold must be in (0, 1), got {threshold}.")
        scores = self.predict_risk_scores(X)
        return (scores >= threshold).astype(int)

    def feature_importances(self) -> pd.Series:
        """Return feature importances from the underlying RandomForestClassifier."""
        if not self.is_fitted or self.base_estimator is None:
            raise ModelNotReadyError(
                "SupervisedFaultRiskModel must be fitted before reading importances."
            )
        return pd.Series(
            self.base_estimator.feature_importances_,
            index=self.feature_names,
            name="importance",
        ).sort_values(ascending=False)


def compute_combined_risk_scores(
    anomaly_scores: np.ndarray | pd.Series,
    supervised_risk_scores: np.ndarray | pd.Series,
    thresholds: RiskThresholds | None = None,
) -> np.ndarray:
    """Combine normalized anomaly scores and supervised risk scores into [0, 1]."""
    rules = thresholds or RiskThresholds()
    a_arr = np.asarray(anomaly_scores, dtype=float)
    s_arr = np.asarray(supervised_risk_scores, dtype=float)
    if a_arr.shape != s_arr.shape:
        raise DataValidationError(
            f"Shape mismatch between anomaly_scores {a_arr.shape} and supervised_risk_scores {s_arr.shape}."
        )
    combined = (rules.anomaly_weight * a_arr) + (rules.supervised_weight * s_arr)
    return np.clip(combined, 0.0, 1.0)


def assign_risk_category(
    combined_score: float,
    anomaly_flag: int,
    supervised_risk_score: float,
    thresholds: RiskThresholds | None = None,
) -> str:
    """Map model outputs to Low, Moderate, High, or Critical inspection priority.

    Precedence rules: Critical if combined_score >= critical_cutoff or if an
    unsupervised anomaly flag co-occurs with supervised_risk_score >=
    critical_supervised_override; High if >= high_cutoff; Moderate if >=
    moderate_cutoff or anomaly_flag == 1; otherwise Low.
    """
    rules = thresholds or RiskThresholds()
    if (
        combined_score >= rules.critical_cutoff
        or (
            anomaly_flag == 1
            and supervised_risk_score >= rules.critical_supervised_override
        )
    ):
        return "Critical"
    if combined_score >= rules.high_cutoff:
        return "High"
    if combined_score >= rules.moderate_cutoff or anomaly_flag == 1:
        return "Moderate"
    return "Low"


def score_risk_batch(
    anomaly_flags: np.ndarray | pd.Series,
    anomaly_scores: np.ndarray | pd.Series,
    supervised_risk_scores: np.ndarray | pd.Series,
    thresholds: RiskThresholds | None = None,
) -> pd.DataFrame:
    """Compute combined risk scores and inspection-prioritisation labels for a batch."""
    rules = thresholds or RiskThresholds()
    combined = compute_combined_risk_scores(
        anomaly_scores=anomaly_scores,
        supervised_risk_scores=supervised_risk_scores,
        thresholds=rules,
    )
    a_flags = np.asarray(anomaly_flags, dtype=int)
    s_scores = np.asarray(supervised_risk_scores, dtype=float)

    categories = [
        assign_risk_category(
            combined_score=float(c),
            anomaly_flag=int(f),
            supervised_risk_score=float(s),
            thresholds=rules,
        )
        for c, f, s in zip(combined, a_flags, s_scores)
    ]

    return pd.DataFrame(
        {
            "anomaly_flag": a_flags,
            "anomaly_score": np.round(np.asarray(anomaly_scores, dtype=float), 4),
            "supervised_risk_score": np.round(s_scores, 4),
            "combined_risk_score": np.round(combined, 4),
            "risk_category": categories,
        }
    )
