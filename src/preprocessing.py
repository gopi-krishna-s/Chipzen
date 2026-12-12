"""Data cleaning, validation, imputation, and causal smoothing for ChipGuard AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import config

VALID_SENSOR_RANGES = {
    "voltage_v": (0.5, 2.5),
    "current_a": (0.05, 15.0),
    "ambient_temp_c": (-40.0, 120.0),
    "freq_ghz": (0.1, 5.0),
    "workload_pct": (0.0, 100.0),
    "r_theta_ja": (1.0, 50.0),
    "eff_area_mm2": (0.01, 2.0),
}


def preprocess_telemetry(
    raw_df: pd.DataFrame,
    smooth_window: int = 3,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean raw chip telemetry while preserving strict chip-level ordering.

    Returns ``(cleaned_df, report_dict)``.
    """
    df = raw_df.copy()
    rows_in = len(df)

    # Standardize sorting and drop duplicate (chip_id, runtime_hours) rows
    df = df.sort_values(["chip_id", "runtime_hours"])
    duplicates_removed = int(df.duplicated(subset=["chip_id", "runtime_hours"]).sum())
    df = df.drop_duplicates(subset=["chip_id", "runtime_hours"], keep="first").reset_index(drop=True)

    # Track and invalidate physically impossible sensor readings
    invalid_counts: dict[str, int] = {}
    for col, (low, high) in VALID_SENSOR_RANGES.items():
        if col not in df.columns:
            continue
        bad_mask = df[col].notna() & ((df[col] < low) | (df[col] > high))
        invalid_counts[col] = int(bad_mask.sum())
        df.loc[bad_mask, col] = np.nan

    missing_before = {
        col: int(df[col].isna().sum())
        for col in VALID_SENSOR_RANGES
        if col in df.columns
    }

    # Impute per chip (linear interpolation -> ffill/bfill -> global median fallback)
    sensor_cols = [c for c in VALID_SENSOR_RANGES if c in df.columns]
    for col in sensor_cols:
        df[col] = df.groupby("chip_id")[col].transform(
            lambda s: s.interpolate(method="linear").ffill().bfill()
        )
        global_median = float(df[col].median())
        df[col] = df[col].fillna(global_median)

    # Light causal smoothing to reduce high-frequency sensor noise
    smooth_cols = [c for c in ("voltage_v", "current_a", "ambient_temp_c", "freq_ghz", "workload_pct") if c in df.columns]
    if smooth_window > 1:
        for col in smooth_cols:
            df[col] = df.groupby("chip_id")[col].transform(
                lambda s: s.rolling(window=smooth_window, min_periods=1).mean()
            )

    # Ensure valid bounds on targets if present
    if "health_score" in df.columns:
        df["health_score"] = df["health_score"].clip(0.0, 100.0)
    if "rul_hours" in df.columns:
        df["rul_hours"] = df["rul_hours"].clip(lower=0.0)
    if "health_score" in df.columns and "risk_category" not in df.columns:
        df["risk_category"] = df["health_score"].apply(config.health_to_risk)

    report = {
        "rows_in": rows_in,
        "rows_out": len(df),
        "num_chips": int(df["chip_id"].nunique()),
        "duplicates_removed": duplicates_removed,
        "invalid_values_replaced": invalid_counts,
        "missing_values_imputed": missing_before,
        "total_invalid_replaced": sum(invalid_counts.values()),
        "total_missing_imputed": sum(missing_before.values()),
        "smooth_window": smooth_window,
        "remaining_nulls": int(df[sensor_cols].isna().sum().sum()),
    }
    return df, report


def clean_and_save(
    raw_path: Path = config.RAW_CSV_PATH,
    out_path: Path = config.CLEAN_CSV_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load raw CSV, preprocess it, and write cleaned CSV."""
    raw_df = pd.read_csv(raw_path)
    clean_df, report = preprocess_telemetry(raw_df)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(out_path, index=False)
    return clean_df, report
