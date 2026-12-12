"""Clean public API surface for Member B (Streamlit Dashboard & What-if Simulator).

Example usage in ``app.py``:
    from src.chipguard_api import (
        get_chip_ids,
        get_fleet_overview,
        get_chip_history,
        predict_sample,
        simulate_what_if,
        get_feature_importance,
        get_evaluation_metrics,
        get_input_ranges,
    )
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import pandas as pd

from . import config
from .backend.service import ChipGuardBackendService
from .prediction import ChipGuardPredictor


@lru_cache(maxsize=1)
def get_predictor() -> ChipGuardPredictor:
    """Return a cached singleton instance of ``ChipGuardPredictor``."""
    return ChipGuardPredictor()


@lru_cache(maxsize=1)
def get_backend_service() -> ChipGuardBackendService:
    """Return a cached backend service (Firestore when configured, else local fallback)."""
    return ChipGuardBackendService(predictor=get_predictor())


def get_storage_mode() -> str:
    """Return active persistence backend: ``'firebase_firestore'`` or ``'local_fallback'``."""
    return get_backend_service().storage_mode


def get_chip_ids() -> list[str]:
    """List all available simulated chip IDs (sorted)."""
    return get_predictor().get_chip_ids()


def get_fleet_overview() -> pd.DataFrame:
    """Return latest snapshot per chip with physics + predicted health, RUL, risk."""
    return get_predictor().get_fleet_overview()


def get_chip_history(chip_id: str) -> pd.DataFrame:
    """Return full time-series telemetry, physics, predictions, and RUL intervals for one chip."""
    return get_predictor().predict_chip_history(chip_id)


def predict_sample(
    inputs: dict[str, float],
    cumulative_damage_override: float | None = None,
    top_k_explanations: int = 6,
) -> dict[str, Any]:
    """Predict health, risk, RUL (+90% conformal interval), XAI drivers, and recommendations."""
    return get_predictor().predict_sample(
        inputs=inputs,
        cumulative_damage_override=cumulative_damage_override,
        top_k_explanations=top_k_explanations,
    )


def simulate_what_if(
    baseline_inputs: dict[str, float],
    modified_inputs: dict[str, float],
) -> dict[str, Any]:
    """Compare baseline vs. modified operating conditions for the What-if Simulator."""
    return get_predictor().simulate_what_if(baseline_inputs, modified_inputs)


def get_feature_importance(top_k: int | None = None) -> list[dict[str, Any]]:
    """Return global feature importances from the full health model."""
    return get_predictor().get_feature_importance(top_k=top_k)


def get_stress_driver_importance(top_k: int | None = None) -> list[dict[str, Any]]:
    """Return operating-stress driver importances (excluding cumulative damage & runtime)."""
    return get_predictor().get_stress_driver_importance(top_k=top_k)


def get_evaluation_metrics() -> dict[str, Any]:
    """Return model evaluation metrics on unseen test chips."""
    return get_predictor().get_evaluation_metrics()


def get_input_ranges() -> dict[str, dict[str, Any]]:
    """Return min/max/default/step metadata for Streamlit What-if sliders."""
    return config.INPUT_BOUNDS


def get_risk_thresholds() -> dict[str, float]:
    """Return Health Score cutoffs for Healthy / Warning / Critical badges."""
    return {
        "healthy_min": config.HEALTHY_THRESHOLD,
        "warning_min": config.WARNING_THRESHOLD,
    }


def get_lstm_benchmark() -> dict[str, Any] | None:
    """Return Random Forest vs. PyTorch LSTM benchmark metrics, if trained."""
    from .lstm_model import load_lstm_benchmark

    return load_lstm_benchmark()


def get_chip_history_with_lstm(chip_id: str) -> pd.DataFrame:
    """Return chip history with optional LSTM sequence predictions overlaid."""
    from .lstm_model import is_lstm_available, predict_chip_lstm_history

    hist = get_chip_history(chip_id)
    if not is_lstm_available():
        return hist
    return predict_chip_lstm_history(hist)


def find_optimal_correction(
    inputs: dict[str, float],
    current_health: float | None = None,
) -> dict[str, Any]:
    """Find optimal DVFS/workload/cooling adjustments for an operating state."""
    from .remediation import find_optimal_correction as _find_fix

    return _find_fix(inputs=inputs, current_health=current_health)


def auto_remediate_chip(
    chip_id: str,
    auto_apply: bool = True,
    hour_index: int = -1,
) -> dict[str, Any]:
    """Detect failure/stress on one chip, find a fix, and optionally apply & log it."""
    return get_backend_service().auto_remediate_chip(
        chip_id=chip_id,
        auto_apply=auto_apply,
        hour_index=hour_index,
    )


def auto_remediate_fleet(
    auto_apply: bool = True,
    target_risks: tuple[str, ...] = ("Warning", "Critical"),
) -> dict[str, Any]:
    """Scan all chips, detect Warning/Critical units, auto-find solutions, and apply."""
    return get_backend_service().auto_remediate_fleet(
        auto_apply=auto_apply,
        target_risks=target_risks,
    )


def get_remediation_history(limit: int = 50) -> list[dict[str, Any]]:
    """Return recent persisted auto-remediation audit logs."""
    return get_backend_service().repo.list_remediations(limit=limit)


def ingest_chip_file(
    file_bytes: bytes,
    filename: str,
    persist: bool = True,
) -> dict[str, Any]:
    """Parse, clean, score, and optionally persist an uploaded .csv or .json chip file."""
    return get_backend_service().ingest_and_analyze_file(
        file_bytes=file_bytes,
        filename=filename,
        persist=persist,
    )


def get_sample_upload_csv_bytes() -> bytes:
    """Return a ready-to-upload 2-chip sample CSV payload for users/judges."""
    from .ingestion import generate_sample_upload_dataframe

    return generate_sample_upload_dataframe().to_csv(index=False).encode("utf-8")


def remediate_uploaded_chip_row(row: dict[str, Any], auto_apply: bool = True) -> dict[str, Any]:
    """Run closed-loop diagnosis and auto-correction on an uploaded chip snapshot."""
    return get_backend_service().remediate_uploaded_row(row=row, auto_apply=auto_apply)
