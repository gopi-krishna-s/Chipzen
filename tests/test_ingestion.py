"""Tests for uploaded chip telemetry (.csv / .json) ingestion and scoring."""

from __future__ import annotations

import json

import pytest

from src import chipguard_api
from src.backend.repository import LocalFallbackRepository
from src.backend.service import ChipGuardBackendService
from src.ingestion import generate_sample_upload_dataframe, parse_uploaded_telemetry


def test_parse_csv_with_aliases_and_defaults():
    csv_text = (
        "id,hours,voltage,current,temp_c,freq,workload\n"
        "MY-CHIP-1,0,1.20,3.0,42.0,1.8,55\n"
        "MY-CHIP-1,1,1.22,3.1,43.0,1.8,58\n"
    )
    df = parse_uploaded_telemetry(csv_text.encode("utf-8"), "custom_chip.csv")
    assert list(df["chip_id"].unique()) == ["MY-CHIP-1"]
    assert "ambient_temp_c" in df.columns
    assert "r_theta_ja" in df.columns
    assert df["regime"].iloc[0] == "Custom"


def test_parse_json_and_missing_column_error():
    payload = [
        {
            "chip_id": "JSON-01",
            "runtime_hours": 0,
            "voltage_v": 1.35,
            "current_a": 4.2,
            "ambient_temp_c": 65.0,
            "freq_ghz": 2.1,
            "workload_pct": 85.0,
        }
    ]
    df = parse_uploaded_telemetry(json.dumps(payload).encode("utf-8"), "chip.json")
    assert len(df) == 1
    assert df["chip_id"].iloc[0] == "JSON-01"

    bad_csv = b"chip_id,runtime_hours,voltage_v\nA,0,1.2\n"
    with pytest.raises(ValueError, match="Missing required column"):
        parse_uploaded_telemetry(bad_csv, "bad.csv")


def test_ingest_and_remediate_uploaded_file_end_to_end(tmp_path):
    repo = LocalFallbackRepository(store_dir=tmp_path)
    service = ChipGuardBackendService(repository=repo)

    sample_bytes = generate_sample_upload_dataframe().to_csv(index=False).encode("utf-8")
    out = service.ingest_and_analyze_file(sample_bytes, "sample_upload_chip.csv", persist=True)

    assert out["chip_ids"] == ["CUSTOM-ECU-01", "CUSTOM-STRESS-02"]
    assert len(out["saved_prediction_ids"]) == 2
    assert len(repo.list_chip_snapshots()) == 2

    scored = out["scored_df"]
    stress_latest = (
        scored[scored["chip_id"] == "CUSTOM-STRESS-02"]
        .sort_values("runtime_hours")
        .iloc[-1]
        .to_dict()
    )
    rem = chipguard_api.remediate_uploaded_chip_row(stress_latest, auto_apply=False)
    assert rem["status"] in ("auto_corrected", "failover_required")
    assert rem["impact"]["damage_reduction_pct"] > 0.0
