"""End-to-end integration tests for the SmartSense AI pipeline and dashboard helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from dashboard.app import _confusion_matrix_figure, _sensor_trend_chart
from run_pipeline import run_end_to_end_pipeline
from smartsense.config import AppConfig


def test_end_to_end_pipeline_reproducible_and_creates_all_artifacts(
    tmp_path: Path,
) -> None:
    cfg = AppConfig(
        project_root=tmp_path,
        raw_data_dir=tmp_path / "data" / "raw",
        processed_data_dir=tmp_path / "data" / "processed",
        models_dir=tmp_path / "models",
        reports_dir=tmp_path / "reports",
        random_seed=42,
    )

    summary = run_end_to_end_pipeline(
        config=cfg,
        records_per_machine=400,
        test_fraction=0.25,
        contamination=0.12,
    )

    assert Path(summary["raw_path"]).exists()
    assert Path(summary["scored_path"]).exists()
    assert Path(summary["bundle_path"]).exists()
    assert Path(summary["dq_report_path"]).exists()
    assert Path(summary["eval_json_path"]).exists()
    assert Path(summary["eval_md_path"]).exists()

    scored_df = pd.read_csv(summary["scored_path"])
    assert len(scored_df) == 2000
    assert set(scored_df["split"].unique()) == {"train", "test"}
    assert set(scored_df["risk_category"].unique()).issubset(
        {"Low", "Moderate", "High", "Critical"}
    )

    eval_json = json.loads(Path(summary["eval_json_path"]).read_text(encoding="utf-8"))
    assert eval_json["data_source"] == "synthetic"
    assert "isolation_forest" in eval_json["models"]
    assert "random_forest_risk" in eval_json["models"]


def test_dashboard_chart_helpers_render_valid_plotly_figures(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=5, freq="1min", tz="UTC"),
            "machine_id": ["MCH-01"] * 5,
            "temperature": [62.0, 63.0, 88.0, 90.0, 64.0],
            "vibration": [2.1, 2.2, 8.5, 9.0, 2.3],
            "pressure": [6.2, 6.1, 5.8, 5.7, 6.2],
            "rpm": [1750.0, 1755.0, 1690.0, 1680.0, 1752.0],
            "motor_current": [28.0, 28.2, 36.0, 37.5, 28.4],
            "anomaly_flag": [0, 0, 1, 1, 0],
        }
    )
    fig = _sensor_trend_chart(df, "temperature")
    assert len(fig.data) == 2

    cm_fig = _confusion_matrix_figure(
        {"tn": 100, "fp": 5, "fn": 3, "tp": 25}, "Test CM"
    )
    assert len(cm_fig.data) == 1
