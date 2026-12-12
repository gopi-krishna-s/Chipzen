"""Structured backend service coordinating ML predictions and persistence."""

from __future__ import annotations

from typing import Any

from ..prediction import ChipGuardPredictor
from ..remediation import find_optimal_correction
from .repository import BackendRepository, get_repository
from .schemas import (
    AlertDoc,
    ChipSnapshotDoc,
    PredictionDoc,
    RemediationDoc,
    WhatIfDoc,
    utc_now_iso,
)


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

    def auto_remediate_chip(
        self,
        chip_id: str,
        auto_apply: bool = True,
        created_by: str = "auto-remediator",
        hour_index: int = -1,
    ) -> dict[str, Any]:
        """Detect chip risk state, find optimal correction, and optionally apply & log it."""
        hist = self.predictor.predict_chip_history(chip_id)
        row = hist.iloc[hour_index]
        pred_health = float(row["pred_health_score"])
        pred_risk = str(row["pred_risk_category"])

        current_inputs = {
            "voltage_v": float(row["voltage_v"]),
            "current_a": float(row["current_a"]),
            "ambient_temp_c": float(row["ambient_temp_c"]),
            "freq_ghz": float(row["freq_ghz"]),
            "workload_pct": float(row["workload_pct"]),
            "runtime_hours": float(row["runtime_hours"]),
            "r_theta_ja": float(row["r_theta_ja"]),
            "eff_area_mm2": float(row["eff_area_mm2"]),
        }

        plan = find_optimal_correction(current_inputs, current_health=pred_health)
        now = utc_now_iso()
        remediation_id: str | None = None

        if auto_apply and plan["status"] != "healthy_no_action":
            rem_doc = RemediationDoc(
                chip_id=chip_id,
                detected_risk=pred_risk,
                detected_health_score=round(pred_health, 2),
                remediation_status=plan["status"],
                root_causes=plan["root_causes"],
                actions_taken=plan["actions_taken"],
                corrected_inputs={k: float(v) for k, v in plan["after"]["inputs"].items()},
                damage_reduction_pct=float(plan["impact"]["damage_reduction_pct"]),
                projected_rul_gain_hours=float(plan["impact"]["projected_rul_gain_hours"]),
                created_by=created_by,
                created_at=now,
            )
            remediation_id = self.repo.save_remediation(rem_doc.to_dict())

            # Update chip snapshot and resolve/acknowledge open risk alert
            self.repo.upsert_chip_snapshot(
                chip_id,
                {
                    "chip_id": chip_id,
                    "remediation_status": plan["status"],
                    "corrected_inputs": rem_doc.corrected_inputs,
                    "damage_reduction_pct": rem_doc.damage_reduction_pct,
                    "projected_rul_gain_hours": rem_doc.projected_rul_gain_hours,
                    "remediated_at": now,
                },
            )
            alert_id = f"{chip_id}-risk-0"
            new_alert_status = "resolved" if plan["status"] == "auto_corrected" else "acknowledged"
            try:
                self.repo.update_alert_status(alert_id, new_alert_status)
            except Exception:
                # Alert may not exist yet if sync_fleet_and_alerts hasn't run
                alert = AlertDoc(
                    chip_id=chip_id,
                    severity="High" if pred_risk == "Critical" else "Medium",
                    category="Auto-Remediation",
                    action="; ".join(plan["actions_taken"]),
                    reason=f"Auto-remediation status: {plan['status']}",
                    status=new_alert_status,
                    created_at=now,
                    updated_at=now,
                )
                self.repo.upsert_alert(alert_id, alert.to_dict())

        return {
            "chip_id": chip_id,
            "regime": str(row["regime"]),
            "detected_health_score": round(pred_health, 2),
            "detected_risk_category": pred_risk,
            "remediation_id": remediation_id,
            "storage_mode": self.storage_mode,
            "auto_applied": bool(auto_apply and plan["status"] != "healthy_no_action"),
            **plan,
        }

    def auto_remediate_fleet(
        self,
        auto_apply: bool = True,
        target_risks: tuple[str, ...] = ("Warning", "Critical"),
        created_by: str = "auto-remediator",
    ) -> dict[str, Any]:
        """Scan fleet for at-risk/failing chips, compute fixes, and apply corrections."""
        fleet_df = self.predictor.get_fleet_overview()
        flagged = fleet_df[fleet_df["pred_risk_category"].isin(target_risks)]

        results: list[dict[str, Any]] = []
        auto_corrected_count = 0
        failover_count = 0
        total_damage_red = 0.0

        for chip_id in flagged["chip_id"].tolist():
            res = self.auto_remediate_chip(chip_id=chip_id, auto_apply=auto_apply, created_by=created_by)
            results.append(res)
            if res["status"] == "auto_corrected":
                auto_corrected_count += 1
            elif res["status"] == "failover_required":
                failover_count += 1
            total_damage_red += float(res["impact"]["damage_reduction_pct"])

        avg_damage_red = round(total_damage_red / max(len(results), 1), 2)
        return {
            "storage_mode": self.storage_mode,
            "total_chips_scanned": int(len(fleet_df)),
            "at_risk_detected": int(len(results)),
            "auto_corrected_count": auto_corrected_count,
            "failover_required_count": failover_count,
            "avg_damage_reduction_pct": avg_damage_red,
            "results": results,
        }

    def ingest_and_analyze_file(
        self,
        file_bytes: bytes,
        filename: str,
        persist: bool = True,
        created_by: str = "ui-upload",
    ) -> dict[str, Any]:
        """Parse uploaded CSV/JSON chip telemetry, score it, and persist latest snapshots."""
        from ..ingestion import analyze_uploaded_telemetry, parse_uploaded_telemetry

        raw_df = parse_uploaded_telemetry(file_bytes, filename)
        scored_df, prep_report = analyze_uploaded_telemetry(raw_df, self.predictor)

        saved_ids: list[str] = []
        if persist:
            now = utc_now_iso()
            latest_idx = scored_df.groupby("chip_id")["runtime_hours"].idxmax()
            for row in scored_df.loc[latest_idx].to_dict(orient="records"):
                chip_id = str(row["chip_id"])
                snap = {
                    "chip_id": chip_id,
                    "regime": str(row.get("regime", "Custom")),
                    "runtime_hours": float(row["runtime_hours"]),
                    "voltage_v": float(row["voltage_v"]),
                    "current_a": float(row["current_a"]),
                    "ambient_temp_c": float(row["ambient_temp_c"]),
                    "freq_ghz": float(row["freq_ghz"]),
                    "workload_pct": float(row["workload_pct"]),
                    "power_w": float(row["power_w"]),
                    "tj_c": float(row["tj_c"]),
                    "em_stress_index": float(row["em_stress_index"]),
                    "pred_health_score": float(row["pred_health_score"]),
                    "pred_rul_hours": float(row["pred_rul_hours"]),
                    "pred_rul_lower": float(row["pred_rul_lower"]),
                    "pred_rul_upper": float(row["pred_rul_upper"]),
                    "pred_risk_category": str(row["pred_risk_category"]),
                    "source_file": filename,
                    "updated_at": now,
                }
                self.repo.upsert_chip_snapshot(chip_id, snap)

                feat_dict = {f: float(row[f]) for f in self.predictor.feature_names}
                pred_res = self.predictor.predict_feature_row(feat_dict)
                pred_doc = PredictionDoc(
                    chip_id=chip_id,
                    health_score=float(pred_res["health_score"]),
                    risk_category=str(pred_res["risk_category"]),
                    rul_hours=float(pred_res["rul_hours"]),
                    rul_lower=float(pred_res["rul_interval"]["lower_hours"]),
                    rul_upper=float(pred_res["rul_interval"]["upper_hours"]),
                    physics=pred_res["physics"],
                    stress_breakdown=pred_res["stress_breakdown"],
                    created_by=created_by,
                    created_at=now,
                )
                saved_ids.append(self.repo.save_prediction(pred_doc.to_dict()))

        return {
            "filename": filename,
            "storage_mode": self.storage_mode,
            "persisted": persist,
            "saved_prediction_ids": saved_ids,
            "chip_ids": sorted(scored_df["chip_id"].unique().tolist()),
            "preprocessing_report": prep_report,
            "scored_df": scored_df,
        }

    def remediate_uploaded_row(
        self,
        row: dict[str, Any],
        auto_apply: bool = True,
        created_by: str = "ui-upload-remediator",
    ) -> dict[str, Any]:
        """Run auto-diagnosis & correction on a row from an uploaded chip file."""
        chip_id = str(row["chip_id"])
        pred_health = float(row["pred_health_score"])
        pred_risk = str(row["pred_risk_category"])
        inputs = {
            "voltage_v": float(row["voltage_v"]),
            "current_a": float(row["current_a"]),
            "ambient_temp_c": float(row["ambient_temp_c"]),
            "freq_ghz": float(row["freq_ghz"]),
            "workload_pct": float(row["workload_pct"]),
            "runtime_hours": float(row["runtime_hours"]),
            "r_theta_ja": float(row.get("r_theta_ja", 12.5)),
            "eff_area_mm2": float(row.get("eff_area_mm2", 0.12)),
        }
        plan = find_optimal_correction(inputs, current_health=pred_health)
        now = utc_now_iso()
        remediation_id: str | None = None

        if auto_apply and plan["status"] != "healthy_no_action":
            rem_doc = RemediationDoc(
                chip_id=chip_id,
                detected_risk=pred_risk,
                detected_health_score=round(pred_health, 2),
                remediation_status=plan["status"],
                root_causes=plan["root_causes"],
                actions_taken=plan["actions_taken"],
                corrected_inputs={k: float(v) for k, v in plan["after"]["inputs"].items()},
                damage_reduction_pct=float(plan["impact"]["damage_reduction_pct"]),
                projected_rul_gain_hours=float(plan["impact"]["projected_rul_gain_hours"]),
                created_by=created_by,
                created_at=now,
            )
            remediation_id = self.repo.save_remediation(rem_doc.to_dict())

        return {
            "chip_id": chip_id,
            "detected_health_score": round(pred_health, 2),
            "detected_risk_category": pred_risk,
            "remediation_id": remediation_id,
            "storage_mode": self.storage_mode,
            **plan,
        }
