"""Synthetic semiconductor telemetry generator for Edge / Automotive SoCs.

Simulates 60 chips across 4 operating regimes:
- Normal
- High-Temp
- High-Stress
- Variable-Workload

Ground-truth health_score, rul_hours, and risk_category are computed from
noise-free physics-coupled Miner's cumulative damage (Arrhenius + Black's EM +
voltage/frequency/workload stress). Realistic sensor noise, small missing-value
gaps, and occasional corrupted sensor readings are injected into the *raw* CSV
so preprocessing performs real, verifiable cleaning.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .physics_features import compute_instant_stress


def _sample_regime_inputs(
    rng: np.random.Generator,
    regime: str,
    n_steps: int,
) -> dict[str, np.ndarray]:
    """Generate clean underlying operating trajectories for a single chip."""
    t = np.arange(n_steps, dtype=float)

    if regime == "Normal":
        base_w = rng.uniform(45.0, 68.0)
        workload = base_w + 10.0 * np.sin(2.0 * np.pi * t / rng.uniform(40, 80)) + rng.normal(0, 3.0, n_steps)
        amb_temp = rng.uniform(35.0, 48.0) + 4.0 * np.sin(2.0 * np.pi * t / 120.0) + rng.normal(0, 1.0, n_steps)
        voltage = rng.uniform(1.15, 1.24) + rng.normal(0, 0.015, n_steps)
        freq = rng.uniform(1.55, 1.90) + 0.08 * np.sin(2.0 * np.pi * t / 90.0) + rng.normal(0, 0.03, n_steps)
    elif regime == "High-Temp":
        base_w = rng.uniform(55.0, 80.0)
        workload = base_w + 12.0 * np.sin(2.0 * np.pi * t / rng.uniform(35, 70)) + rng.normal(0, 4.0, n_steps)
        amb_temp = rng.uniform(62.0, 78.0) + 6.0 * np.sin(2.0 * np.pi * t / 96.0) + rng.normal(0, 1.5, n_steps)
        voltage = rng.uniform(1.18, 1.28) + rng.normal(0, 0.02, n_steps)
        freq = rng.uniform(1.65, 2.05) + rng.normal(0, 0.04, n_steps)
    elif regime == "High-Stress":
        base_w = rng.uniform(75.0, 95.0)
        workload = base_w + 8.0 * np.sin(2.0 * np.pi * t / rng.uniform(25, 50)) + rng.normal(0, 3.5, n_steps)
        amb_temp = rng.uniform(50.0, 68.0) + 5.0 * np.sin(2.0 * np.pi * t / 80.0) + rng.normal(0, 1.5, n_steps)
        voltage = rng.uniform(1.30, 1.46) + rng.normal(0, 0.025, n_steps)
        freq = rng.uniform(2.05, 2.50) + rng.normal(0, 0.05, n_steps)
    elif regime == "Variable-Workload":
        # Bursting square/sinusoidal cycles typical of automotive/edge loads
        period = rng.uniform(20.0, 45.0)
        burst = 0.5 * (1.0 + np.sign(np.sin(2.0 * np.pi * t / period)))
        workload = 28.0 + 62.0 * burst + 8.0 * np.sin(2.0 * np.pi * t / 11.0) + rng.normal(0, 5.0, n_steps)
        amb_temp = rng.uniform(38.0, 60.0) + 9.0 * np.sin(2.0 * np.pi * t / 70.0) + rng.normal(0, 1.8, n_steps)
        voltage = rng.uniform(1.12, 1.32) + 0.08 * burst + rng.normal(0, 0.02, n_steps)
        freq = rng.uniform(1.30, 2.15) + 0.35 * burst + rng.normal(0, 0.04, n_steps)
    else:
        raise ValueError(f"Unknown operating regime: {regime}")

    workload = np.clip(workload, 12.0, 100.0)
    voltage = np.clip(voltage, 0.90, 1.60)
    freq = np.clip(freq, 0.70, 2.90)
    amb_temp = np.clip(amb_temp, 20.0, 92.0)

    # Dynamic current model loosely coupled to V, f, and workload
    current = (
        0.95
        + 1.65 * (workload / 100.0) * (freq / config.NOMINAL_FREQ_GHZ) * (voltage / config.NOMINAL_VOLTAGE_V)
        + 0.45 * (voltage / config.NOMINAL_VOLTAGE_V) ** 1.5
        + rng.normal(0, 0.08, n_steps)
    )
    current = np.clip(current, 1.1, 7.2)

    return {
        "voltage_v": voltage,
        "current_a": current,
        "ambient_temp_c": amb_temp,
        "freq_ghz": freq,
        "workload_pct": workload,
    }


def generate_chip_telemetry(
    num_chips: int = config.NUM_CHIPS,
    seed: int = config.RANDOM_SEED,
    max_hours: int = 550,
    missing_rate: float = 0.008,
    outlier_rate: float = 0.004,
) -> pd.DataFrame:
    """Generate synthetic raw telemetry CSV DataFrame for simulated chips."""
    rng = np.random.default_rng(seed)
    regimes = config.REGIMES
    rows: list[pd.DataFrame] = []

    for idx in range(num_chips):
        chip_id = f"CHIP-{idx + 1:03d}"
        regime = regimes[idx % len(regimes)]

        # Per-chip manufacturing variation
        r_theta_ja = float(np.clip(rng.normal(config.NOMINAL_R_THETA_JA, 1.1), 9.5, 16.5))
        eff_area_mm2 = float(np.clip(rng.normal(config.NOMINAL_EFF_AREA_MM2, 0.008), 0.095, 0.145))
        life_budget = float(np.clip(rng.normal(config.NOMINAL_LIFE_BUDGET, 0.08), 0.78, 1.22))

        traj = _sample_regime_inputs(rng, regime, max_hours)

        # True noise-free stress and degradation (for ground-truth labels)
        stress = compute_instant_stress(
            voltage_v=traj["voltage_v"],
            current_a=traj["current_a"],
            ambient_temp_c=traj["ambient_temp_c"],
            freq_ghz=traj["freq_ghz"],
            workload_pct=traj["workload_pct"],
            r_theta_ja=r_theta_ja,
            eff_area_mm2=eff_area_mm2,
        )

        cum_damage = np.cumsum(stress["instant_damage_rate"])
        health_true = 100.0 * np.clip(1.0 - (cum_damage / life_budget), 0.0, 1.0)

        # Truncate at end-of-life (first hour health hits 0) or capped horizon (min 200h)
        eol_indices = np.where(health_true <= 0.0)[0]
        if len(eol_indices) > 0:
            eol_step = int(max(eol_indices[0] + 1, 120))
        else:
            eol_step = max_hours
        eol_step = min(eol_step, max_hours)

        # Compute true remaining useful life relative to end-of-life
        total_life = float(eol_step - 1)
        runtime_hours = np.arange(eol_step, dtype=float)
        health_slice = health_true[:eol_step]
        rul_hours = np.maximum(total_life - runtime_hours, 0.0)
        risk_category = np.array([config.health_to_risk(h) for h in health_slice])

        # Add slight progressive degradation drift to current (leakage current rises as chip ages)
        aging_factor = 1.0 + 0.08 * (1.0 - health_slice / 100.0)

        # Realistic sensor measurement noise
        voltage_meas = traj["voltage_v"][:eol_step] + rng.normal(0, 0.008, eol_step)
        current_meas = traj["current_a"][:eol_step] * aging_factor + rng.normal(0, 0.05, eol_step)
        amb_temp_meas = traj["ambient_temp_c"][:eol_step] + rng.normal(0, 0.6, eol_step)
        freq_meas = traj["freq_ghz"][:eol_step] + rng.normal(0, 0.015, eol_step)
        workload_meas = traj["workload_pct"][:eol_step] + rng.normal(0, 1.2, eol_step)

        chip_df = pd.DataFrame(
            {
                "chip_id": chip_id,
                "regime": regime,
                "runtime_hours": runtime_hours,
                "voltage_v": np.round(voltage_meas, 4),
                "current_a": np.round(current_meas, 4),
                "ambient_temp_c": np.round(amb_temp_meas, 3),
                "freq_ghz": np.round(freq_meas, 4),
                "workload_pct": np.round(workload_meas, 2),
                "r_theta_ja": round(r_theta_ja, 3),
                "eff_area_mm2": round(eff_area_mm2, 4),
                "health_score": np.round(health_slice, 3),
                "rul_hours": np.round(rul_hours, 2),
                "risk_category": risk_category,
            }
        )
        rows.append(chip_df)

    full_df = pd.concat(rows, ignore_index=True)

    # Inject small missingness and physically invalid sensor spikes into raw data
    sensor_cols = ["voltage_v", "current_a", "ambient_temp_c", "freq_ghz", "workload_pct"]
    n_rows = len(full_df)
    for col in sensor_cols:
        miss_mask = rng.random(n_rows) < missing_rate
        full_df.loc[miss_mask, col] = np.nan

        out_mask = rng.random(n_rows) < outlier_rate
        if col in ("voltage_v", "current_a", "freq_ghz"):
            full_df.loc[out_mask, col] = -9.99  # impossible negative sensor glitch
        elif col == "ambient_temp_c":
            full_df.loc[out_mask, col] = 350.0  # impossible spike
        elif col == "workload_pct":
            full_df.loc[out_mask, col] = 185.0  # impossible >100% glitch

    return full_df[config.RAW_COLUMNS]


def save_raw_dataset(path: Path = config.RAW_CSV_PATH, **kwargs) -> pd.DataFrame:
    """Generate and persist raw synthetic telemetry to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_chip_telemetry(**kwargs)
    df.to_csv(path, index=False)
    return df


if __name__ == "__main__":
    df_raw = save_raw_dataset()
    print(f"Generated {len(df_raw)} rows across {df_raw['chip_id'].nunique()} chips -> {config.RAW_CSV_PATH}")
