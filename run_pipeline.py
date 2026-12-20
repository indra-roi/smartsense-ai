"""End-to-end reproducible execution pipeline for SmartSense AI."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Ensure src/ is importable when running `python run_pipeline.py` directly.
PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pandas as pd

from smartsense.anomaly_detection import UnsupervisedAnomalyDetector
from smartsense.config import AppConfig, load_config
from smartsense.data_generator import generate_synthetic_telemetry, save_raw_telemetry
from smartsense.features import FeatureEngineer
from smartsense.genai_explainer import build_evidence_from_row, explain_anomaly_evidence
from smartsense.logging_config import configure_logging, get_logger
from smartsense.model_evaluation import (
    build_evaluation_report,
    evaluate_binary_predictions,
    save_evaluation_reports,
)
from smartsense.model_persistence import (
    ModelArtifactBundle,
    load_model_bundle,
    save_model_bundle,
)
from smartsense.preprocessing import (
    TelemetryImputer,
    chronological_train_test_split,
    clean_structural_telemetry,
    save_data_quality_report,
)
from smartsense.risk_scoring import RiskThresholds, SupervisedFaultRiskModel

logger = get_logger("pipeline")


def run_end_to_end_pipeline(
    config: AppConfig | None = None,
    records_per_machine: int = 2400,
    test_fraction: float = 0.25,
    contamination: float = 0.12,
) -> dict[str, object]:
    """Execute data generation, preprocessing, feature engineering, training, evaluation, and persistence."""
    cfg = config or load_config()
    cfg.ensure_directories()
    configure_logging(cfg.log_level)

    logger.info("Starting SmartSense AI pipeline (data_mode=%s, seed=%d).", cfg.data_mode, cfg.random_seed)

    # 1. Generate and persist raw synthetic telemetry.
    raw_df = generate_synthetic_telemetry(
        records_per_machine=records_per_machine,
        seed=cfg.random_seed,
    )
    raw_path = save_raw_telemetry(raw_df, cfg.raw_data_dir / "synthetic_telemetry.csv")

    # 2. Structural cleaning, validation, and data-quality reporting.
    cleaned_df, dq_summary = clean_structural_telemetry(raw_df)
    dq_report_path = save_data_quality_report(
        dq_summary, cfg.reports_dir / "data_quality_report.json"
    )

    # 3. Chronological split preserving fault episodes before fitting imputers/baselines.
    train_df, test_df = chronological_train_test_split(
        cleaned_df, test_fraction=test_fraction
    )

    imputer = TelemetryImputer(ffill_limit=3)
    train_imp = imputer.fit_transform(train_df)
    test_imp = imputer.transform(test_df)

    fe = FeatureEngineer(short_window=5, long_window=15)
    train_feat = fe.fit_transform(train_imp)
    test_feat = fe.transform(test_imp)

    X_train = fe.select_feature_matrix(train_feat)
    y_train = train_feat["is_anomaly"].to_numpy(dtype=int)
    X_test = fe.select_feature_matrix(test_feat)
    y_test = test_feat["is_anomaly"].to_numpy(dtype=int)
    chrono_order = train_feat["timestamp"].argsort().to_numpy()

    # 4. Train unsupervised IsolationForest (no labels) and supervised RandomForestClassifier.
    anomaly_detector = UnsupervisedAnomalyDetector(
        contamination=contamination,
        n_estimators=200,
        random_state=cfg.random_seed,
    ).fit(X_train)

    risk_classifier = SupervisedFaultRiskModel(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=5,
        calibrate=True,
        random_state=cfg.random_seed,
    ).fit(X_train, y_train, chronological_order_index=chrono_order)

    # 5. Evaluate honestly on the chronological test split.
    iso_test_preds = anomaly_detector.predict(X_test)
    iso_test_scores = anomaly_detector.score_anomalies(X_test)
    rf_test_preds = risk_classifier.predict(X_test, threshold=0.5)
    rf_test_scores = risk_classifier.predict_risk_scores(X_test)

    iso_metrics = evaluate_binary_predictions(
        y_true=y_test,
        y_pred=iso_test_preds,
        y_score=iso_test_scores,
        model_name="IsolationForest (Unsupervised)",
    )
    rf_metrics = evaluate_binary_predictions(
        y_true=y_test,
        y_pred=rf_test_preds,
        y_score=rf_test_scores,
        model_name="RandomForestClassifier (Supervised)",
    )

    thresholds = RiskThresholds()
    metadata = {
        "random_seed": cfg.random_seed,
        "records_total": int(len(cleaned_df)),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_anomaly_rate": round(float(y_train.mean()), 4),
        "test_anomaly_rate": round(float(y_test.mean()), 4),
        "feature_count": int(len(fe.feature_columns)),
        "contamination": contamination,
        "rf_calibrated": risk_classifier.is_calibrated,
        "risk_thresholds": thresholds.to_dict(),
    }
    eval_report = build_evaluation_report(
        unsupervised_metrics=iso_metrics,
        supervised_metrics=rf_metrics,
        metadata=metadata,
    )
    eval_json_path, eval_md_path = save_evaluation_reports(
        eval_report,
        cfg.reports_dir / "model_evaluation_report.json",
        cfg.reports_dir / "model_evaluation_report.md",
    )

    # 6. Persist model artifact bundle and verify reload + inference.
    bundle = ModelArtifactBundle(
        imputer=imputer,
        feature_engineer=fe,
        anomaly_detector=anomaly_detector,
        risk_classifier=risk_classifier,
        risk_thresholds=thresholds,
        feature_names=list(fe.feature_columns),
        model_config={
            "isolation_forest": {
                "contamination": contamination,
                "n_estimators": 200,
                "random_state": cfg.random_seed,
            },
            "random_forest": {
                "n_estimators": 200,
                "max_depth": 12,
                "min_samples_leaf": 5,
                "class_weight": "balanced_subsample",
                "calibrated": risk_classifier.is_calibrated,
                "random_state": cfg.random_seed,
            },
        },
        training_metadata=metadata,
        evaluation_metrics=eval_report,
    )
    bundle_path = save_model_bundle(bundle, cfg.models_dir / "smartsense_bundle.joblib")
    reloaded_bundle = load_model_bundle(bundle_path)

    # Score train and test separately so rolling features never cross split boundaries.
    scored_train = reloaded_bundle.predict_telemetry(train_df)
    scored_train["split"] = "train"
    scored_test = reloaded_bundle.predict_telemetry(test_df)
    scored_test["split"] = "test"
    scored_all = (
        pd.concat([scored_train, scored_test], ignore_index=True)
        .sort_values(["machine_id", "timestamp"])
        .reset_index(drop=True)
    )

    train_feat.to_csv(cfg.processed_data_dir / "train_features.csv", index=False)
    test_feat.to_csv(cfg.processed_data_dir / "test_features.csv", index=False)
    scored_path = cfg.processed_data_dir / "scored_telemetry.csv"
    scored_all.to_csv(scored_path, index=False)

    # Smoke-check explainer on the highest-risk row (without requiring network/API key).
    top_idx = scored_all["combined_risk_score"].idxmax()
    sample_evidence = build_evidence_from_row(scored_all.loc[top_idx], reloaded_bundle.feature_engineer)
    sample_explanation = explain_anomaly_evidence(
        sample_evidence,
        api_key=None,
        model=cfg.gemini_model,
    )

    logger.info(
        "Pipeline completed. IsolationForest F1=%.4f | RandomForest F1=%.4f | Fallback check=%s",
        iso_metrics["f1_score"],
        rf_metrics["f1_score"],
        sample_explanation.generation_mode,
    )
    return {
        "raw_path": str(raw_path),
        "scored_path": str(scored_path),
        "bundle_path": str(bundle_path),
        "dq_report_path": str(dq_report_path),
        "eval_json_path": str(eval_json_path),
        "eval_md_path": str(eval_md_path),
        "metadata": metadata,
        "isolation_forest_metrics": iso_metrics,
        "random_forest_metrics": rf_metrics,
    }


def main() -> None:
    """Parse CLI arguments and run the end-to-end SmartSense AI pipeline."""
    parser = argparse.ArgumentParser(
        description="Run the SmartSense AI end-to-end training & scoring pipeline."
    )
    parser.add_argument("--records-per-machine", type=int, default=2400)
    parser.add_argument("--test-fraction", type=float, default=0.25)
    parser.add_argument("--contamination", type=float, default=0.12)
    args = parser.parse_args()

    summary = run_end_to_end_pipeline(
        records_per_machine=args.records_per_machine,
        test_fraction=args.test_fraction,
        contamination=args.contamination,
    )
    print("SmartSense AI Pipeline Complete:")
    print(f"  Raw dataset:      {summary['raw_path']}")
    print(f"  Scored dataset:   {summary['scored_path']}")
    print(f"  Model bundle:     {summary['bundle_path']}")
    print(f"  Data quality:     {summary['dq_report_path']}")
    print(f"  Model evaluation: {summary['eval_md_path']}")
    print(f"  IsolationForest:  {summary['isolation_forest_metrics']}")
    print(f"  RandomForest:     {summary['random_forest_metrics']}")


if __name__ == "__main__":
    main()
