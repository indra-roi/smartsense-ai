"""Unit tests for the guardrailed Gemini API explainer and deterministic fallback."""

from __future__ import annotations

import logging

import pytest
from pydantic import ValidationError

from smartsense.exceptions import ExplanationError
from smartsense.genai_explainer import (
    AI_ASSISTED_DISCLAIMER,
    AnomalyEvidence,
    GeminiExplanationPayload,
    build_deterministic_explanation,
    explain_anomaly_evidence,
)


def _sample_evidence() -> AnomalyEvidence:
    return AnomalyEvidence(
        machine_id="MCH-01",
        timestamp="2026-01-02T10:15:00+00:00",
        operating_state="fault_episode",
        data_source="synthetic",
        sensor_readings={
            "temperature": 91.5,
            "vibration": 9.8,
            "pressure": 5.9,
            "rpm": 1680.0,
            "motor_current": 38.4,
        },
        historical_baseline={
            "temperature": 62.0,
            "vibration": 2.2,
            "pressure": 6.2,
            "rpm": 1750.0,
            "motor_current": 28.0,
        },
        sensor_deviations={
            "temperature": {"delta": 29.5, "z_score": 4.9, "pct_diff": 47.6},
            "vibration": {"delta": 7.6, "z_score": 6.3, "pct_diff": 345.5},
            "pressure": {"delta": -0.3, "z_score": -0.5, "pct_diff": -4.8},
            "rpm": {"delta": -70.0, "z_score": -0.8, "pct_diff": -4.0},
            "motor_current": {"delta": 10.4, "z_score": 2.9, "pct_diff": 37.1},
        },
        anomaly_flag=1,
        anomaly_score=0.91,
        supervised_risk_score=0.88,
        combined_risk_score=0.892,
        risk_category="Critical",
    )


def test_missing_api_key_uses_deterministic_fallback() -> None:
    evidence = _sample_evidence()
    result = explain_anomaly_evidence(evidence, api_key=None)

    assert result.generation_mode == "deterministic_fallback"
    assert result.fallback_reason == "missing_api_key"
    assert result.risk_category == "Critical"
    assert result.disclaimer == AI_ASSISTED_DISCLAIMER
    assert len(result.supporting_deviations) >= 1
    assert len(result.recommended_inspection_checks) >= 1


def test_gemini_mocked_structured_response_succeeds() -> None:
    evidence = _sample_evidence()

    def fake_caller(ev: AnomalyEvidence, key: str, model: str, timeout: float) -> GeminiExplanationPayload:
        assert key == "fake-secret-key"
        assert ev.machine_id == "MCH-01"
        return GeminiExplanationPayload(
            why_flagged="Flagged Critical due to simultaneous elevation in vibration and temperature.",
            supporting_deviations=[
                "vibration is 9.8 mm/s vs baseline 2.2 mm/s (z=+6.30).",
                "temperature is 91.5 °C vs baseline 62.0 °C (z=+4.90).",
            ],
            uncertainty_notes="Synthetic telemetry may amplify coupled sensor drifts without real bearing telemetry.",
            recommended_inspection_checks=[
                "Inspect bearing housing and shaft alignment.",
                "Verify cooling airflow and sensor calibration.",
            ],
        )

    result = explain_anomaly_evidence(
        evidence,
        api_key="fake-secret-key",
        gemini_caller=fake_caller,
    )

    assert result.generation_mode == "gemini"
    assert result.fallback_reason is None
    assert "vibration" in result.why_flagged.lower()
    assert result.risk_category == "Critical"


def test_api_timeout_falls_back_gracefully_and_never_logs_key(
    caplog: pytest.LogCaptureFixture,
) -> None:
    evidence = _sample_evidence()
    secret_key = "AIza-SUPER-SECRET-TEST-KEY"

    def timeout_caller(*args) -> GeminiExplanationPayload:
        raise TimeoutError("Simulated request timeout")

    with caplog.at_level(logging.WARNING):
        result = explain_anomaly_evidence(
            evidence,
            api_key=secret_key,
            gemini_caller=timeout_caller,
        )

    assert result.generation_mode == "deterministic_fallback"
    assert result.fallback_reason == "api_timeout"
    assert secret_key not in caplog.text


def test_api_error_raises_when_fallback_disabled() -> None:
    evidence = _sample_evidence()

    def broken_caller(*args) -> GeminiExplanationPayload:
        raise RuntimeError("Simulated API error")

    with pytest.raises(ExplanationError, match="RuntimeError"):
        explain_anomaly_evidence(
            evidence,
            api_key="fake-key",
            allow_fallback=False,
            gemini_caller=broken_caller,
        )


def test_evidence_validation_rejects_missing_sensor_or_bad_bounds() -> None:
    with pytest.raises(ValidationError):
        AnomalyEvidence(
            machine_id="MCH-01",
            timestamp="2026-01-01T00:00:00Z",
            operating_state="normal",
            sensor_readings={"temperature": 60.0},
            historical_baseline={"temperature": 60.0},
            sensor_deviations={},
            anomaly_flag=0,
            anomaly_score=1.5,
            supervised_risk_score=0.1,
            combined_risk_score=0.1,
            risk_category="Low",
        )


def test_deterministic_explanation_handles_low_risk_row() -> None:
    ev = _sample_evidence().model_copy(
        update={
            "anomaly_flag": 0,
            "anomaly_score": 0.12,
            "supervised_risk_score": 0.08,
            "combined_risk_score": 0.096,
            "risk_category": "Low",
        }
    )
    res = build_deterministic_explanation(ev)
    assert res.risk_category == "Low"
    assert "Low" in res.why_flagged
