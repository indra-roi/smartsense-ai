"""Evidence-grounded Gemini API explainer with strict guardrails and offline fallback."""

from __future__ import annotations

import json
import math
from typing import Any, Callable, Literal

import pandas as pd
from pydantic import BaseModel, Field, field_validator

from smartsense.exceptions import DataValidationError, ExplanationError
from smartsense.features import FeatureEngineer
from smartsense.logging_config import get_logger
from smartsense.validation import SENSOR_COLUMNS, SENSOR_UNITS

logger = get_logger("genai_explainer")

AI_ASSISTED_DISCLAIMER = (
    "AI-assisted inspection guidance grounded in synthetic sensor telemetry "
    "and ML model outputs. Not an independent failure diagnosis or OEM maintenance directive."
)

SYSTEM_INSTRUCTION = """You are an industrial telemetry explanation assistant for SmartSense AI.
Your ONLY role is to translate validated ML model outputs and sensor deviations into clear inspection guidance.

MANDATORY GUARDRAILS:
1. Reference ONLY the measurements, baselines, deviations, and model scores provided in the evidence JSON.
2. NEVER invent sensor readings, thresholds, timestamps, or historical facts not present in the evidence.
3. NEVER independently diagnose a confirmed machine failure or override the provided risk_category or model scores.
4. Clearly state uncertainty and note that this demonstration uses synthetic telemetry.
5. Suggest only safe, non-destructive visual/sensor verification checks for human technicians (no teardown or unverified repair claims).
"""


class AnomalyEvidence(BaseModel):
    """Validated evidence package passed to the explainer."""

    machine_id: str = Field(min_length=1)
    timestamp: str = Field(min_length=1)
    operating_state: str = Field(min_length=1)
    data_source: Literal["synthetic"] = "synthetic"
    sensor_readings: dict[str, float]
    historical_baseline: dict[str, float]
    sensor_deviations: dict[str, dict[str, float]]
    anomaly_flag: Literal[0, 1]
    anomaly_score: float = Field(ge=0.0, le=1.0)
    supervised_risk_score: float = Field(ge=0.0, le=1.0)
    combined_risk_score: float = Field(ge=0.0, le=1.0)
    risk_category: Literal["Low", "Moderate", "High", "Critical"]

    @field_validator("sensor_readings", "historical_baseline")
    @classmethod
    def _validate_sensors(cls, value: dict[str, float]) -> dict[str, float]:
        missing = [s for s in SENSOR_COLUMNS if s not in value]
        if missing:
            raise ValueError(f"Missing sensor keys: {missing}")
        for sensor, reading in value.items():
            if not math.isfinite(float(reading)):
                raise ValueError(f"Non-finite value for sensor '{sensor}'.")
        return {k: round(float(v), 4) for k, v in value.items()}


class GeminiExplanationPayload(BaseModel):
    """Structured JSON schema expected from Gemini."""

    why_flagged: str = Field(min_length=10)
    supporting_deviations: list[str] = Field(min_length=1)
    uncertainty_notes: str = Field(min_length=10)
    recommended_inspection_checks: list[str] = Field(min_length=1)

    @field_validator("supporting_deviations", "recommended_inspection_checks")
    @classmethod
    def _non_empty_items(cls, items: list[str]) -> list[str]:
        cleaned = [item.strip() for item in items if item and item.strip()]
        if not cleaned:
            raise ValueError("List must contain at least one non-empty item.")
        return cleaned


class ExplanationResult(BaseModel):
    """Final validated explanation returned to the dashboard or CLI."""

    machine_id: str
    timestamp: str
    risk_category: Literal["Low", "Moderate", "High", "Critical"]
    why_flagged: str
    supporting_deviations: list[str]
    uncertainty_notes: str
    recommended_inspection_checks: list[str]
    generation_mode: Literal["gemini", "deterministic_fallback"]
    fallback_reason: str | None = None
    disclaimer: str = AI_ASSISTED_DISCLAIMER


def build_evidence_from_row(
    row: pd.Series,
    feature_engineer: FeatureEngineer,
) -> AnomalyEvidence:
    """Build a validated AnomalyEvidence object from a scored telemetry row."""
    machine_id = str(row["machine_id"])
    baselines = feature_engineer.machine_baselines.get(
        machine_id, feature_engineer.global_baselines
    )
    if not baselines:
        raise DataValidationError(
            "FeatureEngineer contains no baseline statistics for evidence generation."
        )

    sensor_readings: dict[str, float] = {}
    historical_baseline: dict[str, float] = {}
    sensor_deviations: dict[str, dict[str, float]] = {}

    for sensor in SENSOR_COLUMNS:
        current_val = float(row[sensor])
        base_mean = float(baselines[sensor]["mean"])
        base_std = max(float(baselines[sensor]["std"]), 1e-6)
        delta = current_val - base_mean
        z_score = delta / base_std
        pct_diff = (delta / abs(base_mean)) * 100.0 if abs(base_mean) > 1e-6 else 0.0

        sensor_readings[sensor] = round(current_val, 3)
        historical_baseline[sensor] = round(base_mean, 3)
        sensor_deviations[sensor] = {
            "delta": round(delta, 3),
            "z_score": round(z_score, 2),
            "pct_diff": round(pct_diff, 1),
        }

    return AnomalyEvidence(
        machine_id=machine_id,
        timestamp=str(row["timestamp"]),
        operating_state=str(row.get("operating_state", "unknown")),
        data_source="synthetic",
        sensor_readings=sensor_readings,
        historical_baseline=historical_baseline,
        sensor_deviations=sensor_deviations,
        anomaly_flag=int(row["anomaly_flag"]),
        anomaly_score=float(row["anomaly_score"]),
        supervised_risk_score=float(row["supervised_risk_score"]),
        combined_risk_score=float(row["combined_risk_score"]),
        risk_category=str(row["risk_category"]),
    )


def _ranked_deviations(evidence: AnomalyEvidence) -> list[tuple[str, dict[str, float]]]:
    return sorted(
        evidence.sensor_deviations.items(),
        key=lambda item: abs(item[1].get("z_score", 0.0)),
        reverse=True,
    )


def _inspection_check_for_sensor(sensor: str) -> str:
    checks = {
        "temperature": "Verify cooling airflow, heat-exchanger cleanliness, and thermal sensor calibration.",
        "vibration": "Inspect mounting bolts, shaft alignment, and bearing housing with a handheld vibration meter.",
        "pressure": "Check suction/discharge line valves, seals, and pressure transducer stability.",
        "rpm": "Inspect drive belt/coupling tension and variable-frequency drive speed command consistency.",
        "motor_current": "Verify phase current balance, electrical connections, and mechanical load resistance.",
    }
    return checks.get(
        sensor, f"Perform a visual and sensor-level check for {sensor}."
    )


def build_deterministic_explanation(
    evidence: AnomalyEvidence,
    fallback_reason: str | None = "offline_mode",
) -> ExplanationResult:
    """Generate a deterministic, evidence-grounded explanation without an external LLM."""
    ranked = _ranked_deviations(evidence)
    top_sensors = [s for s, stats in ranked if abs(stats.get("z_score", 0.0)) >= 1.5]
    if not top_sensors:
        top_sensors = [ranked[0][0], ranked[1][0]]

    supporting: list[str] = []
    for sensor, stats in ranked[:3]:
        unit = SENSOR_UNITS.get(sensor, "")
        val = evidence.sensor_readings[sensor]
        base = evidence.historical_baseline[sensor]
        supporting.append(
            f"{sensor}: {val:.2f} {unit} vs. training baseline {base:.2f} {unit} "
            f"(delta {stats['delta']:+.2f} {unit}, {stats['pct_diff']:+.1f}%, z={stats['z_score']:+.2f})."
        )

    if evidence.anomaly_flag == 1 or evidence.risk_category in {"High", "Critical"}:
        why_flagged = (
            f"Machine {evidence.machine_id} at {evidence.timestamp} was assigned "
            f"{evidence.risk_category} inspection priority (combined risk {evidence.combined_risk_score:.2f}, "
            f"unsupervised anomaly score {evidence.anomaly_score:.2f}, supervised risk score "
            f"{evidence.supervised_risk_score:.2f}) during '{evidence.operating_state}' operation, "
            f"primarily associated with deviations in {', '.join(top_sensors)}."
        )
    else:
        why_flagged = (
            f"Machine {evidence.machine_id} at {evidence.timestamp} shows {evidence.risk_category} "
            f"priority (combined risk {evidence.combined_risk_score:.2f}), with sensor values close to "
            f"its training baseline."
        )

    uncertainty_notes = (
        "Scores are derived from synthetic telemetry models; transient operating-state shifts "
        "(such as startup or heavy load) and IsolationForest contamination assumptions can cause "
        "elevated scores without an actual mechanical defect."
    )

    checks = [_inspection_check_for_sensor(s) for s in top_sensors[:3]]
    checks.append(
        "Correlate this reading with adjacent timestamps in the dashboard before scheduling downtime."
    )

    return ExplanationResult(
        machine_id=evidence.machine_id,
        timestamp=evidence.timestamp,
        risk_category=evidence.risk_category,
        why_flagged=why_flagged,
        supporting_deviations=supporting,
        uncertainty_notes=uncertainty_notes,
        recommended_inspection_checks=checks,
        generation_mode="deterministic_fallback",
        fallback_reason=fallback_reason,
    )


def _build_evidence_prompt(evidence: AnomalyEvidence) -> str:
    evidence_json = json.dumps(evidence.model_dump(), indent=2)
    return (
        "Analyze ONLY the validated telemetry evidence below and explain the ML model's "
        "inspection-prioritisation output for an engineer.\n\n"
        f"EVIDENCE_JSON:\n{evidence_json}"
    )


def _default_gemini_caller(
    evidence: AnomalyEvidence,
    api_key: str,
    model: str,
    timeout_seconds: float,
) -> GeminiExplanationPayload:
    """Invoke the official google-genai SDK with structured JSON schema output."""
    from google import genai
    from google.genai import types

    timeout_ms = max(1000, int(timeout_seconds * 1000))
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=timeout_ms),
    )
    response = client.models.generate_content(
        model=model,
        contents=_build_evidence_prompt(evidence),
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.2,
            response_mime_type="application/json",
            response_schema=GeminiExplanationPayload,
        ),
    )

    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, GeminiExplanationPayload):
        return parsed

    raw_text = getattr(response, "text", None)
    if not raw_text:
        raise ExplanationError("Gemini API returned an empty response.")
    return GeminiExplanationPayload.model_validate_json(raw_text)


def explain_anomaly_evidence(
    evidence: AnomalyEvidence,
    api_key: str | None,
    model: str = "gemini-3.5-flash-lite",
    timeout_seconds: float = 15.0,
    allow_fallback: bool = True,
    gemini_caller: Callable[
        [AnomalyEvidence, str, str, float], GeminiExplanationPayload
    ]
    | None = None,
) -> ExplanationResult:
    """Generate a validated, evidence-grounded explanation using Gemini or fallback."""
    if not isinstance(evidence, AnomalyEvidence):
        raise DataValidationError("evidence must be an AnomalyEvidence instance.")

    clean_key = api_key.strip() if api_key else ""
    if not clean_key or clean_key == "your_gemini_api_key_here":
        if not allow_fallback:
            raise ExplanationError("GEMINI_API_KEY is missing or unconfigured.")
        logger.info(
            "GEMINI_API_KEY not configured; returning deterministic fallback explanation for %s.",
            evidence.machine_id,
        )
        return build_deterministic_explanation(
            evidence, fallback_reason="missing_api_key"
        )

    caller = gemini_caller or _default_gemini_caller
    try:
        payload = caller(evidence, clean_key, model, timeout_seconds)
        if not isinstance(payload, GeminiExplanationPayload):
            payload = GeminiExplanationPayload.model_validate(payload)
        return ExplanationResult(
            machine_id=evidence.machine_id,
            timestamp=evidence.timestamp,
            risk_category=evidence.risk_category,
            why_flagged=payload.why_flagged,
            supporting_deviations=payload.supporting_deviations,
            uncertainty_notes=payload.uncertainty_notes,
            recommended_inspection_checks=payload.recommended_inspection_checks,
            generation_mode="gemini",
            fallback_reason=None,
        )
    except TimeoutError as exc:
        logger.warning(
            "Gemini API request timed out for machine %s: %s",
            evidence.machine_id,
            exc,
        )
        if not allow_fallback:
            raise ExplanationError(f"Gemini API timed out: {exc}") from exc
        return build_deterministic_explanation(evidence, fallback_reason="api_timeout")
    except Exception as exc:
        # Never log raw API keys; log exception type and message only.
        logger.warning(
            "Gemini explanation failed (%s) for machine %s; using deterministic fallback.",
            type(exc).__name__,
            evidence.machine_id,
        )
        if not allow_fallback:
            raise ExplanationError(
                f"Gemini explanation failed ({type(exc).__name__}): {exc}"
            ) from exc
        return build_deterministic_explanation(
            evidence, fallback_reason=f"api_error:{type(exc).__name__}"
        )
