"""Tests for closed-loop auto-diagnosis and self-healing remediation."""

from __future__ import annotations

from src import chipguard_api
from src.backend.repository import LocalFallbackRepository
from src.backend.service import ChipGuardBackendService
from src.remediation import find_optimal_correction


def test_find_optimal_correction_reduces_stress_and_extends_rul():
    high_stress = {
        "voltage_v": 1.45,
        "current_a": 5.10,
        "ambient_temp_c": 76.0,
        "freq_ghz": 2.40,
        "workload_pct": 92.0,
        "runtime_hours": 120.0,
    }
    res = find_optimal_correction(high_stress, current_health=55.0)
    assert res["status"] == "auto_corrected"
    assert res["after"]["tj_c"] < res["before"]["tj_c"]
    assert res["after"]["em_stress_index"] < res["before"]["em_stress_index"]
    assert res["after"]["instant_damage_rate"] < res["before"]["instant_damage_rate"]
    assert res["impact"]["damage_reduction_pct"] > 50.0
    assert res["impact"]["projected_rul_gain_hours"] > 0.0
    assert len(res["actions_taken"]) >= 2


def test_exhausted_chip_triggers_failover_honestly():
    stressed = {
        "voltage_v": 1.35,
        "current_a": 4.20,
        "ambient_temp_c": 65.0,
        "freq_ghz": 2.10,
        "workload_pct": 80.0,
        "runtime_hours": 320.0,
    }
    res = find_optimal_correction(stressed, current_health=8.0)
    assert res["status"] == "failover_required"
    assert any("Failover" in a or "Replacement" in a for a in res["actions_taken"])


def test_auto_remediate_chip_and_fleet_persistence(tmp_path):
    repo = LocalFallbackRepository(store_dir=tmp_path)
    service = ChipGuardBackendService(repository=repo)

    # Remediate a Warning mid-life state on CHIP-003 (High-Stress regime)
    hist = service.predictor.predict_chip_history("CHIP-003")
    warn_rows = hist[hist["pred_risk_category"] == "Warning"]
    idx = int(warn_rows.index[0]) if not warn_rows.empty else int(len(hist) * 0.5)

    single = service.auto_remediate_chip("CHIP-003", auto_apply=True, hour_index=idx)
    assert single["remediation_id"].startswith("rem-")
    assert single["auto_applied"] is True
    assert single["impact"]["damage_reduction_pct"] > 0.0

    # Verify audit log and alert state were persisted
    rems = repo.list_remediations(limit=10)
    assert len(rems) == 1
    assert rems[0]["chip_id"] == "CHIP-003"

    # Verify fleet-level API wrapper works
    fleet_summary = chipguard_api.auto_remediate_fleet(auto_apply=False)
    assert fleet_summary["total_chips_scanned"] == 100
    assert fleet_summary["at_risk_detected"] > 0
