"""User-uploaded chip telemetry ingestion (.csv and .json) for ChipGuard AI.

Handles:
- Parsing CSV and JSON telemetry files
- Case-insensitive column normalization + common alias mapping
- Validation of the 7 required telemetry columns + smart defaults for optional ones
- End-to-end preprocessing, physics feature engineering, and ML/conformal scoring
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import config
from .physics_features import add_physics_features
from .prediction import ChipGuardPredictor
from .preprocessing import preprocess_telemetry

REQUIRED_UPLOAD_COLUMNS = (
    "chip_id",
    "runtime_hours",
    "voltage_v",
    "current_a",
    "ambient_temp_c",
    "freq_ghz",
    "workload_pct",
)

COLUMN_ALIASES = {
    "id": "chip_id",
    "chip": "chip_id",
    "device_id": "chip_id",
    "runtime": "runtime_hours",
    "hours": "runtime_hours",
    "time_hours": "runtime_hours",
    "time": "runtime_hours",
    "voltage": "voltage_v",
    "v": "voltage_v",
    "vdd": "voltage_v",
    "current": "current_a",
    "i": "current_a",
    "idd": "current_a",
    "ambient_temp": "ambient_temp_c",
    "temp": "ambient_temp_c",
    "temp_c": "ambient_temp_c",
    "temperature": "ambient_temp_c",
    "temperature_c": "ambient_temp_c",
    "freq": "freq_ghz",
    "frequency": "freq_ghz",
    "frequency_ghz": "freq_ghz",
    "clock_ghz": "freq_ghz",
    "workload": "workload_pct",
    "load": "workload_pct",
    "utilization": "workload_pct",
    "cpu_load": "workload_pct",
    "r_theta": "r_theta_ja",
    "rth_ja": "r_theta_ja",
    "area": "eff_area_mm2",
    "area_mm2": "eff_area_mm2",
}


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Lowercase, snake_case, and map common sensor aliases to canonical names."""
    renamed: dict[str, str] = {}
    for col in df.columns:
        clean = str(col).strip().lower().replace(" ", "_").replace("-", "_")
        renamed[col] = COLUMN_ALIASES.get(clean, clean)
    return df.rename(columns=renamed)


def parse_uploaded_telemetry(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Parse an uploaded ``.csv`` or ``.json`` file into a canonical telemetry DataFrame."""
    ext = Path(filename).suffix.lower()
    if ext == ".csv":
        df = pd.read_csv(io.BytesIO(file_bytes))
    elif ext == ".json":
        text = file_bytes.decode("utf-8")
        try:
            payload = json.loads(text)
            if isinstance(payload, dict):
                # Support {"chips": [...]}, {"data": [...]}, {"telemetry": [...]}
                for key in ("telemetry", "data", "chips", "records", "rows"):
                    if key in payload and isinstance(payload[key], list):
                        payload = payload[key]
                        break
                else:
                    payload = [payload]
            df = pd.DataFrame(payload)
        except json.JSONDecodeError:
            # Try JSON lines format
            df = pd.read_json(io.StringIO(text), lines=True)
    else:
        raise ValueError(f"Unsupported file type '{ext}'. Please upload a .csv or .json file.")

    if df.empty:
        raise ValueError("Uploaded file contains 0 rows.")

    df = _normalize_columns(df)

    missing = [col for col in REQUIRED_UPLOAD_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            "Missing required column(s): "
            + ", ".join(missing)
            + ". Required columns: "
            + ", ".join(REQUIRED_UPLOAD_COLUMNS)
        )

    # Smart defaults for optional metadata / package geometry columns
    if "regime" not in df.columns:
        df["regime"] = "Custom"
    if "r_theta_ja" not in df.columns:
        df["r_theta_ja"] = config.NOMINAL_R_THETA_JA
    if "eff_area_mm2" not in df.columns:
        df["eff_area_mm2"] = config.NOMINAL_EFF_AREA_MM2

    df["chip_id"] = df["chip_id"].astype(str)
    for num_col in (
        "runtime_hours",
        "voltage_v",
        "current_a",
        "ambient_temp_c",
        "freq_ghz",
        "workload_pct",
        "r_theta_ja",
        "eff_area_mm2",
    ):
        df[num_col] = pd.to_numeric(df[num_col], errors="coerce")

    return df


def analyze_uploaded_telemetry(
    raw_df: pd.DataFrame,
    predictor: ChipGuardPredictor,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean uploaded telemetry, compute physics features, and score with ML models."""
    clean_df, prep_report = preprocess_telemetry(raw_df, smooth_window=3)
    feat_df = add_physics_features(clean_df, rolling_window=10, compute_cumulative=True)

    X = feat_df[predictor.feature_names]
    feat_df["pred_health_score"] = np.round(np.clip(predictor.health_model.predict(X), 0.0, 100.0), 2)
    rul_pred = np.clip(predictor.rul_model.predict(X), 0.0, None)
    rul_low, rul_high = predictor.conformal.predict_interval(rul_pred)
    feat_df["pred_rul_hours"] = np.round(rul_pred, 2)
    feat_df["pred_rul_lower"] = np.round(rul_low, 2)
    feat_df["pred_rul_upper"] = np.round(rul_high, 2)
    feat_df["pred_risk_category"] = predictor.risk_model.predict(X)

    return feat_df, prep_report


def generate_sample_upload_dataframe() -> pd.DataFrame:
    """Create a realistic 2-chip sample telemetry DataFrame for user downloads & demos."""
    rng = np.random.default_rng(123)
    rows: list[dict[str, Any]] = []

    # Chip 1: Healthy automotive SoC operating near nominal conditions (80 hours)
    for h in range(80):
        rows.append(
            {
                "chip_id": "CUSTOM-ECU-01",
                "regime": "Normal",
                "runtime_hours": float(h),
                "voltage_v": round(1.19 + float(rng.normal(0, 0.01)), 4),
                "current_a": round(2.95 + float(rng.normal(0, 0.06)), 4),
                "ambient_temp_c": round(41.0 + 2.0 * np.sin(h / 12.0) + float(rng.normal(0, 0.5)), 2),
                "freq_ghz": round(1.75 + float(rng.normal(0, 0.02)), 3),
                "workload_pct": round(52.0 + 8.0 * np.sin(h / 10.0), 1),
            }
        )

    # Chip 2: Over-stressed SoC ramping into thermal/EM Warning state (260 hours)
    for h in range(260):
        ramp = min(1.0, h / 180.0)
        rows.append(
            {
                "chip_id": "CUSTOM-STRESS-02",
                "regime": "High-Stress",
                "runtime_hours": float(h),
                "voltage_v": round(1.26 + 0.14 * ramp + float(rng.normal(0, 0.01)), 4),
                "current_a": round(3.60 + 1.15 * ramp + float(rng.normal(0, 0.07)), 4),
                "ambient_temp_c": round(54.0 + 16.0 * ramp + float(rng.normal(0, 0.8)), 2),
                "freq_ghz": round(1.95 + 0.35 * ramp + float(rng.normal(0, 0.02)), 3),
                "workload_pct": round(min(98.0, 68.0 + 24.0 * ramp), 1),
            }
        )

    return pd.DataFrame(rows)


def save_sample_upload_csv(path: Path = config.DATA_DIR / "sample_upload_chip.csv") -> Path:
    """Persist the ready-to-upload sample CSV file to ``data/sample_upload_chip.csv``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    generate_sample_upload_dataframe().to_csv(path, index=False)
    return path
