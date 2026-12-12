"""Structured backend service coordinating ML predictions and persistence."""

from __future__ import annotations

from typing import Any

from ..prediction import ChipGuardPredictor
from .repository import BackendRepository, get_repository
from .schemas import AlertDoc, ChipSnapshotDoc, PredictionDoc, WhatIfDoc, utc_now_iso


class ChipGuardBackendService:
    """Single orchestration layer combining ``ChipGuardPredictor`` with Firestore/local storage."""

    def __init__(
        self,
        predictor: ChipGuardPredictor | None = None,
        repository: BackendRepository | None = None,
    ) -> None:
        self.predictor = predictor or ChipGuardPredictor()
        self.repo = repository or get_repository()

    @property
    def storage_mode(self) -> str:
        return self.repo.mode

    def run_and_store_prediction(
        self,
        inputs: dict[str, float],
        chip_id: str = "AD-HOC",
        created_by: str = "backend-service",
    ) -> dict[str, Any]:
        """Run ML + physics prediction and persist an immutable prediction record."""
        result = self.predictor.predict_sample(inputs)
        doc = PredictionDoc(
            chip_id=chip_id,
            health_score=float(result["health_score"]),
            risk_category=str(result["risk_category"]),
            rul_hours=float(result["rul_hours"]),
            rul_lower=float(result["rul_interval"]["lower_hours"]),
            rul_upper=float(result["rul_interval"]["upper_hours"]),
            physics=result["physics"],
            stress_breakdown=result["stress_breakdown"],
            created_by=created_by,
            created_at=utc_now_iso(),
        )
        doc_id = self.repo.save_prediction(doc.to_dict())
        return {"prediction_id": doc_id, "storage_mode": self.storage_mode, **result}

    def run_and_store_what_if(
        self,
        baseline_inputs: dict[str, float],
        modified_inputs: dict[str, float],
        created_by: str = "backend-service",
    ) -> dict[str, Any]:
        """Run a What-if comparison and persist the simulation record."""
        sim = self.predictor.simulate_what_if(baseline_inputs, modified_inputs)
        doc = WhatIfDoc(
            baseline_inputs={k: float(v) for k, v in baseline_inputs.items()},
            modified_inputs={k: float(v) for k, v in modified_inputs.items()},
            deltas=sim["deltas"],
            baseline_risk=str(sim["baseline"]["risk_category"]),
            modified_risk=str(sim["modified"]["risk_category"]),
            created_by=created_by,
            created_at=utc_now_iso(),
        )
        sim_id = self.repo.save_what_if(doc.to_dict())
        return {"simulation_id": sim_id, "storage_mode": self.storage_mode, **sim}

    def sync_fleet_and_alerts(self, max_alerts_per_chip: int = 1) -> dict[str, Any]:
        """Push latest fleet snapshots, evaluation report, and active alerts to storage."""
        now = utc_now_iso()
        fleet_df = self.predictor.get_fleet_overview()
        chips_synced = 0
        alerts_synced = 0

        for row in fleet_df.to_dict(orient="records"):
            snap = ChipSnapshotDoc(
                chip_id=str(row["chip_id"]),
                regime=str(row["regime"]),
                runtime_hours=float(row["runtime_hours"]),
                voltage_v=float(row["voltage_v"]),
                current_a=float(row["current_a"]),
                ambient_temp_c=float(row["ambient_temp_c"]),
                freq_ghz=float(row["freq_ghz"]),
                workload_pct=float(row["workload_pct"]),
                power_w=float(row["power_w"]),
                tj_c=float(row["tj_c"]),
                em_stress_index=float(row["em_stress_index"]),
                health_score=float(row["health_score"]),
                pred_health_score=float(row["pred_health_score"]),
                rul_hours=float(row["rul_hours"]),
                pred_rul_hours=float(row["pred_rul_hours"]),
                pred_rul_lower=float(row["pred_rul_lower"]),
                pred_rul_upper=float(row["pred_rul_upper"]),
                risk_category=str(row["risk_category"]),
                pred_risk_category=str(row["pred_risk_category"]),
                updated_at=now,
            )
            self.repo.upsert_chip_snapshot(snap.chip_id, snap.to_dict())
            chips_synced += 1

            # Create deterministic active alert docs for Warning/Critical chips
            if snap.pred_risk_category in ("Warning", "Critical"):
                severity = "High" if snap.pred_risk_category == "Critical" else "Medium"
                action = (
                    "Schedule immediate inspection and prepare replacement."
                    if severity == "High"
                    else "Plan preventive maintenance and inspect thermal headroom."
                )
                alert = AlertDoc(
                    chip_id=snap.chip_id,
                    severity=severity,
                    category="Reliability",
                    action=action,
                    reason=(
                        f"Predicted health {snap.pred_health_score:.1f}% ({snap.pred_risk_category}), "
                        f"RUL {snap.pred_rul_hours:.0f} h (lower bound {snap.pred_rul_lower:.0f} h)."
                    ),
                    status="open",
                    created_at=now,
                    updated_at=now,
                )
                for idx in range(max_alerts_per_chip):
                    alert_id = f"{snap.chip_id}-risk-{idx}"
                    self.repo.upsert_alert(alert_id, alert.to_dict())
                    alerts_synced += 1

        metrics = self.predictor.get_evaluation_metrics()
        self.repo.save_model_report("latest_evaluation", {"updated_at": now, **metrics})

        return {
            "storage_mode": self.storage_mode,
            "chips_synced": chips_synced,
            "alerts_synced": alerts_synced,
            "report_synced": True,
        }
