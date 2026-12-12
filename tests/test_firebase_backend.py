"""Tests for ChipGuard AI structured Firebase/local-fallback backend layer."""

from __future__ import annotations

import pytest

from src.backend.repository import LocalFallbackRepository
from src.backend.schemas import AlertDoc, PredictionDoc, utc_now_iso
from src.backend.service import ChipGuardBackendService


def test_schema_validation_rejects_invalid_values():
    bad_pred = PredictionDoc(
        chip_id="CHIP-001",
        health_score=140.0,  # out of range
        risk_category="Healthy",
        rul_hours=100.0,
        rul_lower=50.0,
        rul_upper=150.0,
        physics={},
        stress_breakdown=[],
        created_by="tester",
        created_at=utc_now_iso(),
    )
    with pytest.raises(ValueError):
        bad_pred.to_dict()

    bad_alert = AlertDoc(
        chip_id="CHIP-001",
        severity="Urgent",  # invalid
        category="Thermal",
        action="Check cooling",
        reason="High Tj",
        status="open",
        created_at=utc_now_iso(),
        updated_at=utc_now_iso(),
    )
    with pytest.raises(ValueError):
        bad_alert.to_dict()


def test_backend_service_end_to_end_local_fallback(tmp_path):
    repo = LocalFallbackRepository(store_dir=tmp_path)
    service = ChipGuardBackendService(repository=repo)
    assert service.storage_mode == "local_fallback"

    # Sync fleet snapshots, alerts & evaluation report
    sync_summary = service.sync_fleet_and_alerts()
    assert sync_summary["chips_synced"] == 100
    assert sync_summary["alerts_synced"] > 0
    assert sync_summary["report_synced"] is True

    chips = repo.list_chip_snapshots()
    assert len(chips) == 100

    # Store prediction & what-if simulation
    base = {
        "voltage_v": 1.20,
        "current_a": 3.00,
        "ambient_temp_c": 42.0,
        "freq_ghz": 1.80,
        "workload_pct": 55.0,
        "runtime_hours": 100.0,
    }
    high = {
        "voltage_v": 1.45,
        "current_a": 5.10,
        "ambient_temp_c": 76.0,
        "freq_ghz": 2.40,
        "workload_pct": 92.0,
        "runtime_hours": 100.0,
    }

    pred = service.run_and_store_prediction(base, chip_id="CHIP-001", created_by="test-user")
    assert pred["prediction_id"].startswith("pred-")

    sim = service.run_and_store_what_if(base, high, created_by="test-user")
    assert sim["simulation_id"].startswith("sim-")
    assert len(repo.list_what_if(limit=5)) == 1

    # Alert status transition
    alerts = repo.list_alerts(status="open", limit=5)
    assert len(alerts) > 0
    alert_id = alerts[0]["id"]
    repo.update_alert_status(alert_id, "acknowledged")
    acked = repo.list_alerts(status="acknowledged", limit=5)
    assert any(a["id"] == alert_id for a in acked)
