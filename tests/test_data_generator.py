"""Unit tests for the synthetic industrial telemetry generator."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from smartsense.data_generator import (
    DEFAULT_MACHINE_PROFILES,
    generate_synthetic_telemetry,
    save_raw_telemetry,
)
from smartsense.exceptions import DataGenerationError
from smartsense.validation import (
    REQUIRED_COLUMNS,
    SIMULATION_SENSOR_RANGES,
    validate_telemetry_dataframe,
)


def test_generated_dataset_record_count_and_schema() -> None:
    df = generate_synthetic_telemetry(records_per_machine=2400, seed=42)
    assert len(df) == 12000
    assert list(df.columns) == list(REQUIRED_COLUMNS)
    assert (df["data_source"] == "synthetic").all()
    validate_telemetry_dataframe(df, strict_ranges=True, require_synthetic_source=True)


def test_generated_dataset_machine_distribution() -> None:
    df = generate_synthetic_telemetry(records_per_machine=500, seed=42)
    counts = df["machine_id"].value_counts().to_dict()
    assert set(counts.keys()) == {p.machine_id for p in DEFAULT_MACHINE_PROFILES}
    assert all(count == 500 for count in counts.values())


def test_generated_dataset_sensor_ranges() -> None:
    df = generate_synthetic_telemetry(records_per_machine=500, seed=42)
    for sensor, (low, high) in SIMULATION_SENSOR_RANGES.items():
        assert (df[sensor] >= low).all()
        assert (df[sensor] <= high).all()


def test_generated_dataset_contains_required_states_and_fault_types() -> None:
    df = generate_synthetic_telemetry(records_per_machine=2400, seed=42)
    states = set(df["operating_state"].unique())
    faults = set(df["fault_type"].unique())

    assert {"normal", "startup", "idle", "heavy_load", "gradual_degradation", "fault_episode"}.issubset(states)
    assert {
        "none",
        "gradual_degradation",
        "temperature_abnormality",
        "excessive_vibration",
        "pressure_instability",
        "rpm_irregularity",
        "motor_current_abnormality",
        "combined_abnormality",
    }.issubset(faults)

    # Normal non-fault records should never carry anomaly labels.
    assert (df.loc[df["fault_type"] == "none", "is_anomaly"] == 0).all()
    # Explicit fault episodes (excluding gradual ramp start) must be labeled anomalous.
    explicit_faults = df["operating_state"] == "fault_episode"
    assert (df.loc[explicit_faults, "is_anomaly"] == 1).all()


def test_generation_reproducibility_with_fixed_seed() -> None:
    df_a = generate_synthetic_telemetry(records_per_machine=300, seed=123)
    df_b = generate_synthetic_telemetry(records_per_machine=300, seed=123)
    df_c = generate_synthetic_telemetry(records_per_machine=300, seed=999)

    pd.testing.assert_frame_equal(df_a, df_b)
    assert not df_a["temperature"].equals(df_c["temperature"])


def test_generator_rejects_invalid_arguments() -> None:
    with pytest.raises(DataGenerationError):
        generate_synthetic_telemetry(records_per_machine=10, seed=42)
    with pytest.raises(DataGenerationError):
        generate_synthetic_telemetry(records_per_machine=200, seed=-5)


def test_save_raw_telemetry_writes_csv(tmp_path: Path) -> None:
    df = generate_synthetic_telemetry(records_per_machine=150, seed=42)
    out = save_raw_telemetry(df, tmp_path / "raw.csv")
    assert out.exists()
    reloaded = pd.read_csv(out)
    assert len(reloaded) == len(df)
