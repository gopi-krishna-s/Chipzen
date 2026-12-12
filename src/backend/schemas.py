"""Typed document schemas matching Cloud Firestore collections & Security Rules."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

from .. import config

ALERT_SEVERITIES = ("High", "Medium", "Low")
ALERT_STATUSES = ("open", "acknowledged", "resolved")
REMEDIATION_STATUSES = ("auto_corrected", "failover_required", "healthy_no_action")


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class ChipSnapshotDoc:
    chip_id: str
    regime: str
    runtime_hours: float
    voltage_v: float
    current_a: float
    ambient_temp_c: float
    freq_ghz: float
    workload_pct: float
    power_w: float
    tj_c: float
    em_stress_index: float
    health_score: float
    pred_health_score: float
    rul_hours: float
    pred_rul_hours: float
    pred_rul_lower: float
    pred_rul_upper: float
    risk_category: str
    pred_risk_category: str
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PredictionDoc:
    chip_id: str
    health_score: float
    risk_category: str
    rul_hours: float
    rul_lower: float
    rul_upper: float
    physics: dict[str, float]
    stress_breakdown: list[dict[str, Any]]
    created_by: str
    created_at: str

    def validate(self) -> None:
        if not (0.0 <= self.health_score <= 100.0):
            raise ValueError(f"health_score must be in [0, 100], got {self.health_score}")
        if self.rul_hours < 0.0:
            raise ValueError(f"rul_hours must be >= 0, got {self.rul_hours}")
        if self.risk_category not in config.RISK_LABELS:
            raise ValueError(f"Invalid risk_category: {self.risk_category}")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)


@dataclass(frozen=True)
class WhatIfDoc:
    baseline_inputs: dict[str, float]
    modified_inputs: dict[str, float]
    deltas: dict[str, Any]
    baseline_risk: str
    modified_risk: str
    created_by: str
    created_at: str

    def validate(self) -> None:
        if self.baseline_risk not in config.RISK_LABELS:
            raise ValueError(f"Invalid baseline_risk: {self.baseline_risk}")
        if self.modified_risk not in config.RISK_LABELS:
            raise ValueError(f"Invalid modified_risk: {self.modified_risk}")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)


@dataclass(frozen=True)
class AlertDoc:
    chip_id: str
    severity: str
    category: str
    action: str
    reason: str
    status: str
    created_at: str
    updated_at: str

    def validate(self) -> None:
        if self.severity not in ALERT_SEVERITIES:
            raise ValueError(f"Invalid alert severity: {self.severity}")
        if self.status not in ALERT_STATUSES:
            raise ValueError(f"Invalid alert status: {self.status}")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)


@dataclass(frozen=True)
class RemediationDoc:
    chip_id: str
    detected_risk: str
    detected_health_score: float
    remediation_status: str
    root_causes: list[str]
    actions_taken: list[str]
    corrected_inputs: dict[str, float]
    damage_reduction_pct: float
    projected_rul_gain_hours: float
    created_by: str
    created_at: str

    def validate(self) -> None:
        if self.detected_risk not in config.RISK_LABELS:
            raise ValueError(f"Invalid detected_risk: {self.detected_risk}")
        if self.remediation_status not in REMEDIATION_STATUSES:
            raise ValueError(f"Invalid remediation_status: {self.remediation_status}")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)
