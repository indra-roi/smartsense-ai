"""Leak-free time-series and machine-baseline feature engineering."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from smartsense.exceptions import FeatureEngineeringError
from smartsense.logging_config import get_logger
from smartsense.validation import SENSOR_COLUMNS

logger = get_logger("features")

DOMAIN_RATIO_DOCS: dict[str, dict[str, str]] = {
    "current_per_krpm": {
        "formula": "motor_current / ((rpm / 1000.0) + 0.1)",
        "units": "A / kRPM",
        "meaning": "Electrical current drawn per 1,000 RPM; increases during mechanical drag or electrical overload.",
    },
    "vibration_per_krpm": {
        "formula": "vibration / ((rpm / 1000.0) + 0.1)",
        "units": "(mm/s) / kRPM",
        "meaning": "Vibration amplitude normalized by shaft speed to distinguish imbalance/bearing wear from high-speed operation.",
    },
    "thermal_current_ratio": {
        "formula": "temperature / (motor_current + 1.0)",
        "units": "°C / A",
        "meaning": "Thermal level per ampere of load; highlights cooling faults or friction heating beyond resistive load.",
    },
}


@dataclass
class FeatureEngineer:
    """Compute causal rolling features, domain ratios, and training-baseline deviations."""

    short_window: int = 5
    long_window: int = 15
    machine_baselines: dict[str, dict[str, dict[str, float]]] = field(
        default_factory=dict
    )
    global_baselines: dict[str, dict[str, float]] = field(default_factory=dict)
    feature_columns: list[str] = field(default_factory=list)
    is_fitted: bool = False

    def __post_init__(self) -> None:
        if self.short_window < 2 or self.long_window < self.short_window:
            raise FeatureEngineeringError(
                "Windows must satisfy 2 <= short_window <= long_window."
            )

    @staticmethod
    def _compute_baseline_stats(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
        stats: dict[str, dict[str, float]] = {}
        for sensor in SENSOR_COLUMNS:
            mean_val = float(frame[sensor].mean())
            std_val = float(frame[sensor].std(ddof=0))
            if not np.isfinite(std_val) or std_val < 1e-6:
                std_val = 1.0
            stats[sensor] = {"mean": mean_val, "std": std_val}
        return stats

    def fit(self, train_df: pd.DataFrame) -> FeatureEngineer:
        """Learn per-machine normal-operation baselines strictly from training data."""
        if train_df.empty:
            raise FeatureEngineeringError("Cannot fit FeatureEngineer on empty DataFrame.")

        for col in ("machine_id", "timestamp", *SENSOR_COLUMNS):
            if col not in train_df.columns:
                raise FeatureEngineeringError(f"Missing required column '{col}'.")

        # Prefer non-anomalous training rows so baselines represent healthy operation.
        if "is_anomaly" in train_df.columns:
            healthy_global = train_df.loc[train_df["is_anomaly"] == 0]
            if healthy_global.empty:
                healthy_global = train_df
        else:
            healthy_global = train_df

        self.global_baselines = self._compute_baseline_stats(healthy_global)
        self.machine_baselines = {}

        for machine_id, m_df in train_df.groupby("machine_id", sort=True):
            if "is_anomaly" in m_df.columns:
                healthy_m = m_df.loc[m_df["is_anomaly"] == 0]
                if healthy_m.empty:
                    healthy_m = m_df
            else:
                healthy_m = m_df
            self.machine_baselines[str(machine_id)] = self._compute_baseline_stats(
                healthy_m
            )

        self.feature_columns = self._expected_feature_columns()
        self.is_fitted = True
        return self

    def _expected_feature_columns(self) -> list[str]:
        cols: list[str] = list(SENSOR_COLUMNS)
        for sensor in SENSOR_COLUMNS:
            cols.extend(
                [
                    f"{sensor}_roll_mean_{self.short_window}",
                    f"{sensor}_roll_mean_{self.long_window}",
                    f"{sensor}_roll_std_{self.long_window}",
                    f"{sensor}_roll_min_{self.long_window}",
                    f"{sensor}_roll_max_{self.long_window}",
                    f"{sensor}_delta_1",
                    f"{sensor}_delta_{self.short_window}",
                    f"{sensor}_roc_1",
                    f"{sensor}_dev_baseline",
                    f"{sensor}_zscore_baseline",
                ]
            )
        cols.extend(DOMAIN_RATIO_DOCS.keys())
        return cols

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate strictly causal time-series and baseline deviation features."""
        if not self.is_fitted:
            raise FeatureEngineeringError(
                "FeatureEngineer must be fitted on training data before calling transform()."
            )
        if df.empty:
            raise FeatureEngineeringError("Cannot transform an empty DataFrame.")

        out = df.sort_values(["machine_id", "timestamp"], kind="mergesort").reset_index(
            drop=True
        )
        grouped = out.groupby("machine_id", sort=False)

        for sensor in SENSOR_COLUMNS:
            series = grouped[sensor]
            # pandas rolling() without center=True uses current + past observations ONLY.
            out[f"{sensor}_roll_mean_{self.short_window}"] = (
                series.rolling(window=self.short_window, min_periods=1)
                .mean()
                .reset_index(level=0, drop=True)
            )
            out[f"{sensor}_roll_mean_{self.long_window}"] = (
                series.rolling(window=self.long_window, min_periods=1)
                .mean()
                .reset_index(level=0, drop=True)
            )
            out[f"{sensor}_roll_std_{self.long_window}"] = (
                series.rolling(window=self.long_window, min_periods=1)
                .std(ddof=0)
                .fillna(0.0)
                .reset_index(level=0, drop=True)
            )
            out[f"{sensor}_roll_min_{self.long_window}"] = (
                series.rolling(window=self.long_window, min_periods=1)
                .min()
                .reset_index(level=0, drop=True)
            )
            out[f"{sensor}_roll_max_{self.long_window}"] = (
                series.rolling(window=self.long_window, min_periods=1)
                .max()
                .reset_index(level=0, drop=True)
            )

            delta_1 = series.diff(1).fillna(0.0)
            prev_val = series.shift(1).fillna(out[sensor])
            out[f"{sensor}_delta_1"] = delta_1
            out[f"{sensor}_delta_{self.short_window}"] = series.diff(
                self.short_window
            ).fillna(0.0)
            out[f"{sensor}_roc_1"] = delta_1 / (prev_val.abs() + 1e-3)

            # Machine-level baseline deviations using training-only baselines.
            baseline_means = out["machine_id"].map(
                lambda m: self.machine_baselines.get(str(m), self.global_baselines)[
                    sensor
                ]["mean"]
            )
            baseline_stds = out["machine_id"].map(
                lambda m: self.machine_baselines.get(str(m), self.global_baselines)[
                    sensor
                ]["std"]
            )
            out[f"{sensor}_dev_baseline"] = out[sensor] - baseline_means
            out[f"{sensor}_zscore_baseline"] = (
                out[sensor] - baseline_means
            ) / baseline_stds

        # Documented domain ratios with stabilized denominators.
        krpm = (out["rpm"] / 1000.0) + 0.1
        out["current_per_krpm"] = out["motor_current"] / krpm
        out["vibration_per_krpm"] = out["vibration"] / krpm
        out["thermal_current_ratio"] = out["temperature"] / (out["motor_current"] + 1.0)

        return out

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """Fit baseline statistics on training data and return engineered features."""
        return self.fit(train_df).transform(train_df)

    def select_feature_matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract strictly numerical model inputs, excluding labels and IDs."""
        if not self.is_fitted:
            raise FeatureEngineeringError("FeatureEngineer must be fitted first.")
        missing = [col for col in self.feature_columns if col not in df.columns]
        if missing:
            raise FeatureEngineeringError(
                f"Engineered DataFrame is missing feature columns: {missing}."
            )
        return df[self.feature_columns].astype(float)
