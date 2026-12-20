"""Physics-inspired synthetic industrial IoT telemetry simulator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from smartsense.exceptions import DataGenerationError, DataValidationError
from smartsense.logging_config import get_logger
from smartsense.validation import (
    REQUIRED_COLUMNS,
    SIMULATION_SENSOR_RANGES,
    validate_telemetry_dataframe,
)

logger = get_logger("data_generator")


@dataclass(frozen=True, slots=True)
class MachineProfile:
    """Machine-specific nominal operating parameters for synthetic simulation."""

    machine_id: str
    nominal_temp: float
    nominal_vibration: float
    nominal_pressure: float
    nominal_rpm: float
    nominal_current: float
    thermal_sensitivity: float = 1.0


DEFAULT_MACHINE_PROFILES: tuple[MachineProfile, ...] = (
    MachineProfile("MCH-01", 62.0, 2.2, 6.2, 1750.0, 28.0, 1.00),
    MachineProfile("MCH-02", 66.5, 2.5, 6.8, 1900.0, 32.0, 1.05),
    MachineProfile("MCH-03", 58.0, 1.9, 5.6, 1500.0, 24.0, 0.95),
    MachineProfile("MCH-04", 70.0, 2.8, 7.4, 2100.0, 36.0, 1.10),
    MachineProfile("MCH-05", 64.0, 2.3, 6.5, 1800.0, 30.0, 1.02),
)


@dataclass(frozen=True, slots=True)
class FaultEpisodeSpec:
    """Specification for a temporally coherent synthetic fault episode."""

    start_idx: int
    duration: int
    fault_type: str
    severity: float = 1.0


def _build_episode_schedule(
    records_per_machine: int,
    machine_index: int,
) -> list[FaultEpisodeSpec]:
    """Build deterministic fault episodes across both early and late timelines.

    Episodes are positioned so they do not straddle the 75% chronological split
    boundary while covering every required fault category across the fleet.
    """
    if records_per_machine < 400:
        # Compact schedule for small test fixtures.
        return [
            FaultEpisodeSpec(
                start_idx=max(30, int(records_per_machine * 0.25)),
                duration=max(12, int(records_per_machine * 0.08)),
                fault_type="temperature_abnormality",
                severity=1.0,
            ),
            FaultEpisodeSpec(
                start_idx=max(int(records_per_machine * 0.80), int(records_per_machine * 0.78)),
                duration=max(12, int(records_per_machine * 0.08)),
                fault_type="excessive_vibration",
                severity=1.0,
            ),
        ]

    # Full-scale schedule covering all 7 fault/degradation modes across machines.
    early_fault_cycle = (
        "temperature_abnormality",
        "excessive_vibration",
        "pressure_instability",
        "rpm_irregularity",
        "motor_current_abnormality",
    )
    late_fault_cycle = (
        "combined_abnormality",
        "temperature_abnormality",
        "excessive_vibration",
        "pressure_instability",
        "motor_current_abnormality",
    )

    offset = machine_index * 22
    scale = records_per_machine / 2400.0

    def scaled(idx: int) -> int:
        return int(round(idx * scale))

    return [
        FaultEpisodeSpec(
            start_idx=scaled(260 + offset),
            duration=scaled(55),
            fault_type=early_fault_cycle[machine_index % len(early_fault_cycle)],
            severity=0.95,
        ),
        FaultEpisodeSpec(
            start_idx=scaled(690 + offset),
            duration=scaled(60),
            fault_type=early_fault_cycle[(machine_index + 1) % len(early_fault_cycle)],
            severity=1.05,
        ),
        FaultEpisodeSpec(
            start_idx=scaled(1140 + offset),
            duration=scaled(95),
            fault_type="gradual_degradation",
            severity=0.90,
        ),
        FaultEpisodeSpec(
            start_idx=scaled(1510 + offset),
            duration=scaled(55),
            fault_type="rpm_irregularity" if machine_index % 2 == 0 else "combined_abnormality",
            severity=1.10,
        ),
        # Chronological test window (> 75% = 1800) starts cleanly after 1800.
        FaultEpisodeSpec(
            start_idx=scaled(1890 + (machine_index * 15)),
            duration=scaled(65),
            fault_type=late_fault_cycle[machine_index % len(late_fault_cycle)],
            severity=1.05,
        ),
        FaultEpisodeSpec(
            start_idx=scaled(2140 + (machine_index * 12)),
            duration=scaled(80),
            fault_type="gradual_degradation" if machine_index % 2 == 1 else "combined_abnormality",
            severity=1.10,
        ),
    ]


def _smooth_envelope(step: int, duration: int) -> float:
    """Compute a smooth ramp-in / plateau / ramp-out envelope in [0, 1]."""
    if duration <= 1:
        return 1.0
    progress = step / max(1, duration - 1)
    if progress < 0.2:
        return progress / 0.2
    if progress > 0.85:
        return max(0.25, (1.0 - progress) / 0.15)
    return 1.0


def _base_operating_states(n_steps: int, machine_index: int) -> list[str]:
    """Create realistic repeating startup, idle, normal, and heavy-load regimes."""
    states = ["normal"] * n_steps
    cycle_len = 360
    phase_shift = (machine_index * 35) % cycle_len

    for idx in range(n_steps):
        pos = (idx + phase_shift) % cycle_len
        if pos < 18:
            states[idx] = "idle"
        elif pos < 36:
            states[idx] = "startup"
        elif 190 <= pos < 250:
            states[idx] = "heavy_load"
        else:
            states[idx] = "normal"
    return states


def _simulate_single_machine(
    profile: MachineProfile,
    machine_index: int,
    records_per_machine: int,
    start_timestamp: pd.Timestamp,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate physics-inspired time-series telemetry for a single machine.

    Combines a 360-minute operating-state cycle, AR(1) process drift (phi=0.85),
    a 720-minute diurnal sine wave, coupled sensor physics, and first-order
    thermal inertia (0.86 prior + 0.14 target). Scheduled gradual_degradation
    episodes set is_anomaly=1 once normalized severity reaches >= 0.35.
    """
    timestamps = pd.date_range(
        start=start_timestamp,
        periods=records_per_machine,
        freq="1min",
        tz="UTC",
    )

    states = _base_operating_states(records_per_machine, machine_index)
    fault_types = ["none"] * records_per_machine
    episode_ids = ["NONE"] * records_per_machine
    is_anomaly = np.zeros(records_per_machine, dtype=int)
    fault_envelopes = np.zeros(records_per_machine, dtype=float)

    episodes = _build_episode_schedule(records_per_machine, machine_index)
    for ep_num, spec in enumerate(episodes, start=1):
        end_idx = min(records_per_machine, spec.start_idx + spec.duration)
        if spec.start_idx >= records_per_machine or end_idx <= spec.start_idx:
            continue
        ep_id = f"EP-{profile.machine_id}-{ep_num:02d}"
        actual_duration = end_idx - spec.start_idx
        for local_i, global_i in enumerate(range(spec.start_idx, end_idx)):
            fault_types[global_i] = spec.fault_type
            episode_ids[global_i] = ep_id
            if spec.fault_type == "gradual_degradation":
                # Gradual monotonic drift; flagged anomalous once drift exceeds 35%.
                env = (local_i + 1) / max(1, actual_duration) * spec.severity
                states[global_i] = "gradual_degradation"
                is_anomaly[global_i] = 1 if env >= 0.35 else 0
            else:
                env = _smooth_envelope(local_i, actual_duration) * spec.severity
                states[global_i] = "fault_episode"
                is_anomaly[global_i] = 1
            fault_envelopes[global_i] = env

    # Pre-allocate sensor arrays with thermal inertia for temperature.
    temperature = np.zeros(records_per_machine, dtype=float)
    vibration = np.zeros(records_per_machine, dtype=float)
    pressure = np.zeros(records_per_machine, dtype=float)
    rpm = np.zeros(records_per_machine, dtype=float)
    motor_current = np.zeros(records_per_machine, dtype=float)

    prev_temp = profile.nominal_temp - 4.0
    ar_noise = 0.0

    for i in range(records_per_machine):
        state = states[i]
        fault = fault_types[i]
        env = fault_envelopes[i]

        # Autocorrelated process fluctuation (slow industrial drift).
        ar_noise = 0.85 * ar_noise + float(rng.normal(0.0, 0.015))
        diurnal = 0.03 * np.sin(2.0 * np.pi * i / 720.0)

        if state == "idle":
            load = 0.22 + ar_noise * 0.3
        elif state == "startup":
            # Smooth startup ramp inside the startup window.
            load = 0.35 + 0.50 * ((i % 18) / 18.0) + ar_noise * 0.4
        elif state == "heavy_load":
            load = 1.20 + diurnal + ar_noise
        else:
            load = 0.96 + diurnal + ar_noise

        load = float(np.clip(load, 0.15, 1.35))

        # Coupled physical relationships.
        rpm_val = profile.nominal_rpm * (0.30 + 0.70 * load) + float(rng.normal(0.0, 18.0))
        current_val = (
            profile.nominal_current * (0.20 + 0.80 * load) * (rpm_val / max(profile.nominal_rpm, 1.0)) ** 0.25
            + float(rng.normal(0.0, 0.65))
        )
        pressure_val = profile.nominal_pressure * (0.45 + 0.55 * load) + float(rng.normal(0.0, 0.12))
        vib_val = profile.nominal_vibration * (0.40 + 0.60 * load) + float(rng.normal(0.0, 0.14))
        target_temp = (
            profile.nominal_temp * (0.68 + 0.32 * load) * profile.thermal_sensitivity
            + 0.18 * max(0.0, current_val - profile.nominal_current)
        )

        # Inject physically coupled fault signatures.
        if fault == "gradual_degradation":
            vib_val += 3.2 * env + float(rng.normal(0.0, 0.22))
            target_temp += 14.0 * env
            current_val += 4.5 * env
        elif fault == "temperature_abnormality":
            target_temp += 28.0 * env + float(rng.normal(0.0, 0.8))
            current_val += 3.5 * env
        elif fault == "excessive_vibration":
            vib_val += 8.5 * env + float(rng.normal(0.0, 0.55))
            rpm_val -= 95.0 * env
        elif fault == "pressure_instability":
            oscillation = np.sin(i * 0.9) * 1.9 * env
            pressure_val += (-2.2 * env) + oscillation + float(rng.normal(0.0, 0.35))
            current_val += 2.2 * env
        elif fault == "rpm_irregularity":
            hunting = np.sin(i * 0.7) * 260.0 * env
            rpm_val += (-310.0 * env) + hunting + float(rng.normal(0.0, 55.0))
            vib_val += 2.0 * env
        elif fault == "motor_current_abnormality":
            current_val += 18.5 * env + float(rng.normal(0.0, 1.1))
            target_temp += 9.5 * env
        elif fault == "combined_abnormality":
            target_temp += 22.0 * env
            vib_val += 7.2 * env + float(rng.normal(0.0, 0.45))
            pressure_val -= 1.8 * env + np.sin(i * 0.8) * 1.1 * env
            rpm_val -= 240.0 * env + float(rng.normal(0.0, 40.0))
            current_val += 14.0 * env

        # First-order thermal lag keeps temperature realistic over consecutive minutes.
        temp_val = 0.86 * prev_temp + 0.14 * target_temp + float(rng.normal(0.0, 0.28))
        prev_temp = temp_val

        # Clip strictly to documented synthetic simulation bounds.
        temperature[i] = np.clip(temp_val, *SIMULATION_SENSOR_RANGES["temperature"])
        vibration[i] = np.clip(vib_val, *SIMULATION_SENSOR_RANGES["vibration"])
        pressure[i] = np.clip(pressure_val, *SIMULATION_SENSOR_RANGES["pressure"])
        rpm[i] = np.clip(rpm_val, *SIMULATION_SENSOR_RANGES["rpm"])
        motor_current[i] = np.clip(current_val, *SIMULATION_SENSOR_RANGES["motor_current"])

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "machine_id": profile.machine_id,
            "temperature": np.round(temperature, 3),
            "vibration": np.round(vibration, 3),
            "pressure": np.round(pressure, 3),
            "rpm": np.round(rpm, 2),
            "motor_current": np.round(motor_current, 3),
            "operating_state": states,
            "fault_type": fault_types,
            "fault_episode_id": episode_ids,
            "is_anomaly": is_anomaly,
            "data_source": "synthetic",
        }
    )
    return df[list(REQUIRED_COLUMNS)]


def generate_synthetic_telemetry(
    records_per_machine: int = 2400,
    seed: int = 42,
    profiles: tuple[MachineProfile, ...] = DEFAULT_MACHINE_PROFILES,
    start_timestamp: str = "2026-01-01T00:00:00Z",
) -> pd.DataFrame:
    """Generate reproducible synthetic telemetry across a fleet of machines."""
    if records_per_machine < 100:
        raise DataGenerationError(
            f"records_per_machine must be >= 100, got {records_per_machine}."
        )
    if not profiles:
        raise DataGenerationError("At least one MachineProfile must be provided.")
    if seed < 0:
        raise DataGenerationError(f"seed must be non-negative, got {seed}.")

    try:
        start_ts = pd.Timestamp(start_timestamp)
        if start_ts.tzinfo is None:
            start_ts = start_ts.tz_localize("UTC")
    except Exception as exc:
        raise DataGenerationError(
            f"Invalid start_timestamp '{start_timestamp}': {exc}"
        ) from exc

    rng = np.random.default_rng(seed)
    frames = [
        _simulate_single_machine(
            profile=profile,
            machine_index=idx,
            records_per_machine=records_per_machine,
            start_timestamp=start_ts,
            rng=rng,
        )
        for idx, profile in enumerate(profiles)
    ]

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(["machine_id", "timestamp"]).reset_index(drop=True)

    try:
        validate_telemetry_dataframe(
            combined,
            strict_ranges=True,
            require_synthetic_source=True,
        )
    except DataValidationError as exc:
        raise DataGenerationError(
            f"Generated synthetic telemetry failed validation: {exc}"
        ) from exc

    logger.info(
        "Generated %d synthetic telemetry records across %d machines (seed=%d).",
        len(combined),
        len(profiles),
        seed,
    )
    return combined


def save_raw_telemetry(df: pd.DataFrame, output_path: Path) -> Path:
    """Validate and persist synthetic telemetry to CSV under data/raw/."""
    validate_telemetry_dataframe(df, strict_ranges=True, require_synthetic_source=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Saved raw synthetic telemetry to %s", output_path)
    return output_path
