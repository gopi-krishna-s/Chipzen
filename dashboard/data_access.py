"""Cached data-access wrappers strictly using src.chipguard_api."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.chipguard_api import (
    auto_remediate_chip,
    auto_remediate_fleet,
    find_optimal_correction,
    get_chip_history,
    get_chip_history_with_lstm,
    get_chip_ids,
    get_evaluation_metrics,
    get_feature_importance,
    get_fleet_overview,
    get_input_ranges,
    get_lstm_benchmark,
    get_remediation_history,
    get_risk_thresholds,
    get_sample_upload_csv_bytes,
    get_storage_mode,
    get_stress_driver_importance,
    ingest_chip_file,
    predict_sample,
    remediate_uploaded_chip_row,
    simulate_what_if,
)


@st.cache_data(show_spinner=False)
def cached_chip_ids() -> list[str]:
    return get_chip_ids()


@st.cache_data(show_spinner=False)
def cached_fleet_overview() -> pd.DataFrame:
    return get_fleet_overview()


@st.cache_data(show_spinner=False)
def cached_chip_history(chip_id: str) -> pd.DataFrame:
    return get_chip_history(chip_id)


@st.cache_data(show_spinner=False)
def cached_chip_history_with_lstm(chip_id: str) -> pd.DataFrame:
    return get_chip_history_with_lstm(chip_id)


@st.cache_data(show_spinner=False)
def cached_lstm_benchmark() -> dict[str, Any] | None:
    return get_lstm_benchmark()


def cached_storage_mode() -> str:
    return get_storage_mode()


@st.cache_data(show_spinner=False)
def cached_feature_importance(top_k: int = 10) -> list[dict[str, Any]]:
    return get_feature_importance(top_k=top_k)


@st.cache_data(show_spinner=False)
def cached_stress_driver_importance(top_k: int = 10) -> list[dict[str, Any]]:
    return get_stress_driver_importance(top_k=top_k)


@st.cache_data(show_spinner=False)
def cached_evaluation_metrics() -> dict[str, Any]:
    return get_evaluation_metrics()


@st.cache_data(show_spinner=False)
def cached_input_ranges() -> dict[str, dict[str, Any]]:
    return get_input_ranges()


@st.cache_data(show_spinner=False)
def cached_risk_thresholds() -> dict[str, float]:
    return get_risk_thresholds()


@st.cache_data(show_spinner=False)
def cached_predict_sample(
    inputs_items: tuple[tuple[str, float], ...],
    cumulative_damage_override: float | None = None,
    top_k_explanations: int = 6,
) -> dict[str, Any]:
    return predict_sample(
        inputs=dict(inputs_items),
        cumulative_damage_override=cumulative_damage_override,
        top_k_explanations=top_k_explanations,
    )


def run_what_if(
    baseline_inputs: dict[str, float],
    modified_inputs: dict[str, float],
) -> dict[str, Any]:
    return simulate_what_if(baseline_inputs, modified_inputs)


def run_find_optimal_correction(
    inputs: dict[str, float],
    current_health: float | None = None,
) -> dict[str, Any]:
    return find_optimal_correction(inputs=inputs, current_health=current_health)


def run_auto_remediate_fleet(auto_apply: bool = True) -> dict[str, Any]:
    return auto_remediate_fleet(auto_apply=auto_apply)


def run_auto_remediate_chip(
    chip_id: str,
    auto_apply: bool = True,
    hour_index: int = -1,
) -> dict[str, Any]:
    return auto_remediate_chip(chip_id=chip_id, auto_apply=auto_apply, hour_index=hour_index)


@st.cache_data(ttl=15, show_spinner=False)
def fetch_remediation_history(limit: int = 50) -> list[dict[str, Any]]:
    return get_remediation_history(limit=limit)


def run_ingest_chip_file(
    file_bytes: bytes,
    filename: str,
    persist: bool = True,
) -> dict[str, Any]:
    return ingest_chip_file(file_bytes=file_bytes, filename=filename, persist=persist)


@st.cache_data(show_spinner=False)
def cached_sample_upload_csv_bytes() -> bytes:
    return get_sample_upload_csv_bytes()


def run_remediate_uploaded_chip_row(
    row: dict[str, Any],
    auto_apply: bool = True,
) -> dict[str, Any]:
    return remediate_uploaded_chip_row(row=row, auto_apply=auto_apply)
