"""SmartSense AI — Industrial IoT Anomaly Detection & Predictive Maintenance Dashboard."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from smartsense.config import AppConfig, load_config
from smartsense.genai_explainer import (
    AI_ASSISTED_DISCLAIMER,
    build_evidence_from_row,
    explain_anomaly_evidence,
)
from smartsense.model_persistence import ModelArtifactBundle, load_model_bundle
from smartsense.validation import SENSOR_COLUMNS, SENSOR_UNITS

DISCLOSURE_TEXT = (
    "Demonstration built using synthetic industrial sensor data. Model outputs are "
    "experimental and intended for portfolio demonstration and inspection-prioritisation research."
)

RISK_COLOR_MAP = {
    "Low": "#2E8B57",
    "Moderate": "#E69F00",
    "High": "#D55E00",
    "Critical": "#B22222",
}


@st.cache_resource
def get_app_config() -> AppConfig:
    """Load and cache validated application configuration for the dashboard."""
    return load_config(project_root=PROJECT_ROOT)


@st.cache_resource
def get_model_bundle(bundle_path_str: str) -> ModelArtifactBundle:
    """Load and cache the persisted joblib model artifact bundle."""
    return load_model_bundle(Path(bundle_path_str))


@st.cache_data
def load_scored_telemetry(csv_path_str: str) -> pd.DataFrame:
    """Load scored telemetry CSV, parse UTC timestamps, and sort per machine."""
    df = pd.read_csv(csv_path_str)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.sort_values(["machine_id", "timestamp"]).reset_index(drop=True)


@st.cache_data
def load_json_report(json_path_str: str) -> dict[str, Any]:
    """Load a JSON report file if present, returning an empty dict otherwise."""
    path = Path(json_path_str)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _sensor_trend_chart(machine_df: pd.DataFrame, sensor: str) -> go.Figure:
    """Build a Plotly time-series chart with detected anomaly markers overlaid."""
    unit = SENSOR_UNITS[sensor]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=machine_df["timestamp"],
            y=machine_df[sensor],
            mode="lines",
            name=f"{sensor} ({unit})",
            line=dict(color="#1f77b4", width=1.8),
        )
    )
    flagged = machine_df[machine_df["anomaly_flag"] == 1]
    if not flagged.empty:
        fig.add_trace(
            go.Scatter(
                x=flagged["timestamp"],
                y=flagged[sensor],
                mode="markers",
                name="Detected Anomaly",
                marker=dict(color="#d62728", size=6, symbol="circle"),
            )
        )
    fig.update_layout(
        title=f"{sensor.replace('_', ' ').title()} ({unit})",
        xaxis_title="Timestamp (UTC)",
        yaxis_title=f"{sensor.replace('_', ' ').title()} ({unit})",
        height=310,
        margin=dict(l=40, r=20, t=45, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def _confusion_matrix_figure(cm_dict: dict[str, int], title: str) -> go.Figure:
    """Render a 2x2 Plotly confusion-matrix heatmap from TN/FP/FN/TP counts."""
    z = [
        [cm_dict["tn"], cm_dict["fp"]],
        [cm_dict["fn"], cm_dict["tp"]],
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Predicted Normal (0)", "Predicted Anomaly (1)"],
            y=["Actual Normal (0)", "Actual Anomaly (1)"],
            text=[[str(v) for v in row] for row in z],
            texttemplate="%{text}",
            colorscale="Blues",
            showscale=False,
        )
    )
    fig.update_layout(
        title=title,
        height=320,
        margin=dict(l=40, r=20, t=45, b=40),
    )
    return fig


def main() -> None:
    """Render the 6-tab SmartSense AI Streamlit telemetry intelligence dashboard."""
    st.set_page_config(
        page_title="SmartSense AI | Industrial Telemetry Intelligence",
        page_icon="⚙️",
        layout="wide",
    )

    st.title("SmartSense AI — Industrial IoT Anomaly & Risk Intelligence")
    st.warning(DISCLOSURE_TEXT)

    cfg = get_app_config()
    scored_path = cfg.processed_data_dir / "scored_telemetry.csv"
    bundle_path = cfg.models_dir / "smartsense_bundle.joblib"
    dq_path = cfg.reports_dir / "data_quality_report.json"
    eval_path = cfg.reports_dir / "model_evaluation_report.json"

    missing_artifacts = [
        p for p in (scored_path, bundle_path, dq_path, eval_path) if not p.exists()
    ]
    if missing_artifacts:
        st.error(
            "Pipeline outputs are missing. Please run `python run_pipeline.py` from the "
            "project root first to generate synthetic telemetry, train models, and build reports."
        )
        st.code("python run_pipeline.py", language="powershell")
        st.stop()

    try:
        df = load_scored_telemetry(str(scored_path))
        bundle = get_model_bundle(str(bundle_path))
        dq_report = load_json_report(str(dq_path))
        eval_report = load_json_report(str(eval_path))
    except Exception as exc:
        st.error(f"Failed to load SmartSense AI artifacts: {exc}")
        st.stop()

    # Sidebar controls
    st.sidebar.header("Telemetry Filters")
    split_options = ["All", "test", "train"]
    selected_split = st.sidebar.selectbox("Evaluation Split", split_options, index=0)

    all_machines = sorted(df["machine_id"].unique().tolist())
    selected_machines = st.sidebar.multiselect(
        "Machines", all_machines, default=all_machines
    )
    risk_options = ["Low", "Moderate", "High", "Critical"]
    selected_risks = st.sidebar.multiselect(
        "Risk Categories", risk_options, default=risk_options
    )

    st.sidebar.divider()
    st.sidebar.subheader("Runtime & Provenance")
    st.sidebar.info("Data Source: `synthetic` (Simulated Fleet)")
    if cfg.gemini_api_key:
        st.sidebar.success(f"Gemini API: Key detected ({cfg.gemini_model})")
    else:
        st.sidebar.warning("Gemini API: Offline Fallback Mode (no GEMINI_API_KEY)")

    filtered = df.copy()
    if selected_split != "All" and "split" in filtered.columns:
        filtered = filtered[filtered["split"] == selected_split]
    if selected_machines:
        filtered = filtered[filtered["machine_id"].isin(selected_machines)]
    if selected_risks:
        filtered = filtered[filtered["risk_category"].isin(selected_risks)]

    tabs = st.tabs(
        [
            "A. Overview",
            "B. Machine Monitoring",
            "C. Anomaly Intelligence",
            "D. Model Performance",
            "E. Gemini AI Explanation",
            "F. Data Quality",
        ]
    )

    # ------------------------------------------------------------------
    # A. OVERVIEW
    # ------------------------------------------------------------------
    with tabs[0]:
        st.subheader("Fleet Health & Inspection Prioritisation Overview")
        total_records = len(filtered)
        total_machines = filtered["machine_id"].nunique()
        detected_anomalies = int((filtered["anomaly_flag"] == 1).sum())
        high_risk_machines = int(
            filtered.loc[
                filtered["risk_category"].isin(["High", "Critical"]), "machine_id"
            ].nunique()
        )

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Sensor Records", f"{total_records:,}")
        c2.metric("Machines", f"{total_machines}")
        c3.metric("Detected Anomalies", f"{detected_anomalies:,}")
        c4.metric("High/Critical Machines", f"{high_risk_machines}")
        c5.metric("Data Source", "SYNTHETIC")

        if filtered.empty:
            st.info("No records match the current sidebar filters.")
        else:
            col_left, col_right = st.columns(2)
            with col_left:
                risk_counts = (
                    filtered["risk_category"]
                    .value_counts()
                    .reindex(risk_options, fill_value=0)
                    .reset_index()
                )
                risk_counts.columns = ["risk_category", "count"]
                fig_risk = px.bar(
                    risk_counts,
                    x="risk_category",
                    y="count",
                    color="risk_category",
                    color_discrete_map=RISK_COLOR_MAP,
                    title="Inspection Risk Category Distribution",
                    labels={"risk_category": "Risk Category", "count": "Record Count"},
                )
                st.plotly_chart(fig_risk, use_container_width=True)

            with col_right:
                machine_summary = (
                    filtered.groupby("machine_id", as_index=False)
                    .agg(
                        records=("timestamp", "count"),
                        anomalies=("anomaly_flag", "sum"),
                        mean_risk=("combined_risk_score", "mean"),
                        max_risk=("combined_risk_score", "max"),
                        high_or_critical=(
                            "risk_category",
                            lambda s: int(s.isin(["High", "Critical"]).sum()),
                        ),
                    )
                    .sort_values("max_risk", ascending=False)
                )
                fig_m = px.bar(
                    machine_summary,
                    x="machine_id",
                    y="high_or_critical",
                    color="max_risk",
                    title="High & Critical Risk Readings by Machine",
                    labels={
                        "machine_id": "Machine ID",
                        "high_or_critical": "High/Critical Count",
                        "max_risk": "Max Risk Score",
                    },
                    color_continuous_scale="YlOrRd",
                )
                st.plotly_chart(fig_m, use_container_width=True)

            st.markdown("#### Machine Prioritisation Summary")
            st.dataframe(machine_summary, use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # B. MACHINE MONITORING
    # ------------------------------------------------------------------
    with tabs[1]:
        st.subheader("Machine-Level Sensor Telemetry")
        target_machine = st.selectbox("Select Machine", all_machines, key="monitor_machine")
        m_df = df[df["machine_id"] == target_machine].sort_values("timestamp")
        if selected_split != "All" and "split" in m_df.columns:
            m_df = m_df[m_df["split"] == selected_split]

        if m_df.empty:
            st.info("No records available for the selected machine and split.")
        else:
            latest = m_df.iloc[-1]
            st.caption(
                f"Latest Timestamp: `{latest['timestamp']}` | "
                f"Operating State: `{latest['operating_state']}` | "
                f"Risk Category: `{latest['risk_category']}`"
            )
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Temperature", f"{latest['temperature']:.2f} °C")
            k2.metric("Vibration", f"{latest['vibration']:.2f} mm/s")
            k3.metric("Pressure", f"{latest['pressure']:.2f} bar")
            k4.metric("RPM", f"{latest['rpm']:.0f} RPM")
            k5.metric("Motor Current", f"{latest['motor_current']:.2f} A")

            col_a, col_b = st.columns(2)
            with col_a:
                st.plotly_chart(_sensor_trend_chart(m_df, "temperature"), use_container_width=True)
                st.plotly_chart(_sensor_trend_chart(m_df, "pressure"), use_container_width=True)
                st.plotly_chart(_sensor_trend_chart(m_df, "motor_current"), use_container_width=True)
            with col_b:
                st.plotly_chart(_sensor_trend_chart(m_df, "vibration"), use_container_width=True)
                st.plotly_chart(_sensor_trend_chart(m_df, "rpm"), use_container_width=True)

    # ------------------------------------------------------------------
    # C. ANOMALY INTELLIGENCE
    # ------------------------------------------------------------------
    with tabs[2]:
        st.subheader("Detected Anomaly Events & Sensor Deviations")
        flagged_df = filtered[
            (filtered["anomaly_flag"] == 1)
            | (filtered["risk_category"].isin(["Moderate", "High", "Critical"]))
        ].sort_values("combined_risk_score", ascending=False)

        st.write(f"Showing **{len(flagged_df):,}** flagged or elevated-risk observations.")

        display_cols = [
            "timestamp",
            "machine_id",
            "split",
            "operating_state",
            "risk_category",
            "combined_risk_score",
            "anomaly_score",
            "supervised_risk_score",
            "anomaly_flag",
            *SENSOR_COLUMNS,
        ]
        existing_cols = [c for c in display_cols if c in flagged_df.columns]
        st.dataframe(flagged_df[existing_cols].head(300), use_container_width=True, hide_index=True)

        csv_bytes = flagged_df[existing_cols].to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Filtered Anomaly Events (CSV)",
            data=csv_bytes,
            file_name="smartsense_filtered_anomalies.csv",
            mime="text/csv",
        )

        if not flagged_df.empty:
            st.markdown("#### Baseline Z-Score Deviation Profile (Top Risk Event)")
            top_row = flagged_df.iloc[0]
            z_data = pd.DataFrame(
                [
                    {
                        "sensor": f"{s} ({SENSOR_UNITS[s]})",
                        "z_score": float(top_row.get(f"{s}_zscore_baseline", 0.0)),
                    }
                    for s in SENSOR_COLUMNS
                ]
            )
            fig_z = px.bar(
                z_data,
                x="sensor",
                y="z_score",
                title=(
                    f"Top Event Deviations — {top_row['machine_id']} at {top_row['timestamp']}"
                ),
                labels={"sensor": "Sensor", "z_score": "Z-Score vs. Training Baseline"},
            )
            st.plotly_chart(fig_z, use_container_width=True)

    # ------------------------------------------------------------------
    # D. MODEL PERFORMANCE
    # ------------------------------------------------------------------
    with tabs[3]:
        st.subheader("Chronological Test Set Evaluation & Model Comparison")
        st.info(eval_report.get("disclaimer", DISCLOSURE_TEXT))

        iso = eval_report["models"]["isolation_forest"]
        rf = eval_report["models"]["random_forest_risk"]

        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.markdown("#### Unsupervised: IsolationForest")
            m1, m2, m3 = st.columns(3)
            m1.metric("Precision", f"{iso['precision']:.3f}")
            m2.metric("Recall", f"{iso['recall']:.3f}")
            m3.metric("F1-Score", f"{iso['f1_score']:.3f}")
            st.plotly_chart(
                _confusion_matrix_figure(iso["confusion_matrix"], "IsolationForest Confusion Matrix"),
                use_container_width=True,
            )

        with col_m2:
            st.markdown("#### Supervised: RandomForestClassifier")
            r1, r2, r3 = st.columns(3)
            r1.metric("Precision", f"{rf['precision']:.3f}")
            r2.metric("Recall", f"{rf['recall']:.3f}")
            r3.metric("F1-Score", f"{rf['f1_score']:.3f}")
            st.plotly_chart(
                _confusion_matrix_figure(rf["confusion_matrix"], "RandomForest Confusion Matrix"),
                use_container_width=True,
            )

        comp_df = pd.DataFrame(
            [
                {
                    "Model": iso["model_name"],
                    "Precision": iso["precision"],
                    "Recall": iso["recall"],
                    "F1-Score": iso["f1_score"],
                    "ROC-AUC": iso.get("roc_auc"),
                    "PR-AUC": iso.get("pr_auc"),
                },
                {
                    "Model": rf["model_name"],
                    "Precision": rf["precision"],
                    "Recall": rf["recall"],
                    "F1-Score": rf["f1_score"],
                    "ROC-AUC": rf.get("roc_auc"),
                    "PR-AUC": rf.get("pr_auc"),
                },
            ]
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        st.markdown("#### Transparent Risk-Scoring Rules & Limitations")
        st.json(eval_report.get("metadata", {}).get("risk_thresholds", {}))
        for lim in eval_report.get("limitations", []):
            st.markdown(f"- {lim}")

    # ------------------------------------------------------------------
    # E. GEMINI AI EXPLANATION
    # ------------------------------------------------------------------
    with tabs[4]:
        st.subheader("Evidence-Grounded AI Inspection Guidance")
        st.caption(AI_ASSISTED_DISCLAIMER)

        candidates = filtered[
            filtered["risk_category"].isin(["Critical", "High", "Moderate"])
        ].sort_values("combined_risk_score", ascending=False)
        if candidates.empty:
            candidates = filtered.sort_values("combined_risk_score", ascending=False)

        if candidates.empty:
            st.info("No candidate events available under the current filters.")
        else:
            top_candidates = candidates.head(50).reset_index(drop=True)
            labels = [
                f"{row['machine_id']} | {row['timestamp']} | {row['risk_category']} (score={row['combined_risk_score']:.2f})"
                for _, row in top_candidates.iterrows()
            ]
            selected_idx = st.selectbox(
                "Select Flagged Machine Event",
                options=list(range(len(labels))),
                format_func=lambda idx: labels[idx],
            )
            chosen_row = top_candidates.iloc[selected_idx]
            evidence = build_evidence_from_row(chosen_row, bundle.feature_engineer)

            with st.expander("View Validated Evidence Payload Sent to Explainer"):
                st.json(evidence.model_dump())

            if st.button("Generate Inspection Explanation", type="primary"):
                with st.spinner("Generating evidence-grounded guidance..."):
                    explanation = explain_anomaly_evidence(
                        evidence=evidence,
                        api_key=cfg.gemini_api_key,
                        model=cfg.gemini_model,
                    )

                if explanation.generation_mode == "gemini":
                    st.success("Generated via Gemini API (Structured Evidence Mode)")
                else:
                    st.info(
                        f"Generated via Offline Deterministic Fallback ({explanation.fallback_reason})"
                    )

                st.markdown("**Why Flagged**")
                st.write(explanation.why_flagged)

                st.markdown("**Supporting Sensor Evidence**")
                for item in explanation.supporting_deviations:
                    st.markdown(f"- {item}")

                st.markdown("**Uncertainty & Modeling Caveats**")
                st.write(explanation.uncertainty_notes)

                st.markdown("**Suggested Human Inspection Checks**")
                for check in explanation.recommended_inspection_checks:
                    st.markdown(f"- {check}")

                st.caption(explanation.disclaimer)

    # ------------------------------------------------------------------
    # F. DATA QUALITY
    # ------------------------------------------------------------------
    with tabs[5]:
        st.subheader("Raw Telemetry Data Quality & Validation Report")
        dq1, dq2, dq3, dq4, dq5 = st.columns(5)
        dq1.metric("Total Raw Rows", f"{dq_report.get('total_rows', 0):,}")
        dq2.metric("Missing Values", f"{dq_report.get('total_missing_values', 0)}")
        dq3.metric("Duplicate Records", f"{dq_report.get('duplicate_records', 0)}")
        dq4.metric("Invalid Readings", f"{dq_report.get('total_invalid_readings', 0)}")
        status_text = "PASSED" if dq_report.get("validation_passed", False) else "CLEANED"
        dq5.metric("Validation Status", status_text)

        col_dq1, col_dq2 = st.columns(2)
        with col_dq1:
            missing_df = pd.DataFrame(
                list(dq_report.get("missing_values_by_column", {}).items()),
                columns=["Column", "Missing Count"],
            )
            st.markdown("#### Missing Values by Column")
            st.dataframe(missing_df, use_container_width=True, hide_index=True)

        with col_dq2:
            invalid_df = pd.DataFrame(
                list(dq_report.get("invalid_readings_by_sensor", {}).items()),
                columns=["Sensor", "Out-of-Range Count"],
            )
            st.markdown("#### Invalid Readings by Sensor")
            st.dataframe(invalid_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
