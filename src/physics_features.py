"""Physics-inspired stress calculations and feature engineering for ChipGuard AI.

Implements:
- Electrical power: P = V * I
- Junction temperature: Tj = T_ambient + (P * R_theta_JA)
- Current density: J = I / A_eff
- Arrhenius thermal acceleration factor
- Black's equation electromigration (EM) stress index
- Voltage & frequency stress factors
- Miner's rule cumulative damage indicator
- Causal rolling stress features (per chip_id, ordered by runtime_hours)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def compute_instant_stress(
    voltage_v: np.ndarray | float,
    current_a: np.ndarray | float,
    ambient_temp_c: np.ndarray | float,
    freq_ghz: np.ndarray | float,
    workload_pct: np.ndarray | float,
    r_theta_ja: np.ndarray | float = config.NOMINAL_R_THETA_JA,
    eff_area_mm2: np.ndarray | float = config.NOMINAL_EFF_AREA_MM2,
) -> dict[str, np.ndarray | float]:
    """Compute instantaneous physics-inspired stress indicators.

    Works identically on scalar floats (for single-sample / What-if inference)
    and NumPy arrays / Pandas Series (for vectorized batch processing).
    """
    v = np.asarray(voltage_v, dtype=float)
    i = np.asarray(current_a, dtype=float)
    t_amb = np.asarray(ambient_temp_c, dtype=float)
    f = np.asarray(freq_ghz, dtype=float)
    w = np.clip(np.asarray(workload_pct, dtype=float), 0.0, 100.0)
    r_th = np.asarray(r_theta_ja, dtype=float)
    area = np.maximum(np.asarray(eff_area_mm2, dtype=float), 1e-6)

    # Core equations
    power_w = v * i
    tj_c = t_amb + (power_w * r_th)
    current_density = i / area

    # Arrhenius thermal acceleration relative to T_ref (clipped to avoid overflow)
    tj_k = np.maximum(tj_c + 273.15, 200.0)
    exponent = (config.ACTIVATION_ENERGY_EV / config.BOLTZMANN_EV_PER_K) * (
        (1.0 / config.T_REF_K) - (1.0 / tj_k)
    )
    arrhenius_factor = np.exp(np.clip(exponent, -10.0, 6.0))

    # Black's equation inspired electromigration stress index
    j_ratio = np.maximum(current_density / config.NOMINAL_CURRENT_DENSITY, 0.0)
    em_stress_index = (j_ratio ** config.EM_CURRENT_EXPONENT) * arrhenius_factor

    # Normalized electrical, frequency, and workload stress factors
    voltage_stress_factor = (v / config.NOMINAL_VOLTAGE_V) ** 2.0
    freq_stress_factor = f / config.NOMINAL_FREQ_GHZ
    workload_factor = 0.5 + 0.5 * (w / 100.0)

    thermal_stress_ratio = tj_c / config.MAX_JUNCTION_TEMP_C
    power_density_norm = power_w / config.NOMINAL_POWER_W

    # Coupled instantaneous degradation rate (Miner's rule increment per hour)
    combined_stress = (
        0.42 * arrhenius_factor
        + 0.28 * em_stress_index
        + 0.15 * voltage_stress_factor
        + 0.10 * freq_stress_factor
        + 0.05 * workload_factor
    )
    instant_damage_rate = config.BASE_DAMAGE_PER_HOUR * combined_stress * workload_factor

    result = {
        "power_w": power_w,
        "tj_c": tj_c,
        "current_density_a_mm2": current_density,
        "arrhenius_factor": arrhenius_factor,
        "em_stress_index": em_stress_index,
        "voltage_stress_factor": voltage_stress_factor,
        "freq_stress_factor": freq_stress_factor,
        "workload_factor": workload_factor,
        "thermal_stress_ratio": thermal_stress_ratio,
        "power_density_norm": power_density_norm,
        "instant_damage_rate": instant_damage_rate,
    }

    if np.ndim(voltage_v) == 0 and np.ndim(current_a) == 0:
        return {k: float(val) for k, val in result.items()}
    return result


def add_physics_features(
    df: pd.DataFrame,
    rolling_window: int = 10,
    compute_cumulative: bool = True,
) -> pd.DataFrame:
    """Append physics-inspired features to a telemetry DataFrame.

    Assumes rows can be grouped by ``chip_id`` (if present) and ordered by
    ``runtime_hours``. Rolling statistics are strictly causal (backward-looking).
    """
    out = df.copy()
    has_chip_id = "chip_id" in out.columns

    if has_chip_id:
        out = out.sort_values(["chip_id", "runtime_hours"]).reset_index(drop=True)
    elif "runtime_hours" in out.columns:
        out = out.sort_values("runtime_hours").reset_index(drop=True)

    r_th = out["r_theta_ja"] if "r_theta_ja" in out.columns else config.NOMINAL_R_THETA_JA
    area = out["eff_area_mm2"] if "eff_area_mm2" in out.columns else config.NOMINAL_EFF_AREA_MM2

    stress = compute_instant_stress(
        voltage_v=out["voltage_v"].to_numpy(),
        current_a=out["current_a"].to_numpy(),
        ambient_temp_c=out["ambient_temp_c"].to_numpy(),
        freq_ghz=out["freq_ghz"].to_numpy(),
        workload_pct=out["workload_pct"].to_numpy(),
        r_theta_ja=r_th,
        eff_area_mm2=area,
    )

    for col, values in stress.items():
        out[col] = values

    if compute_cumulative:
        if has_chip_id:
            out["cumulative_damage"] = out.groupby("chip_id")["instant_damage_rate"].cumsum()
        else:
            out["cumulative_damage"] = out["instant_damage_rate"].cumsum()
    elif "cumulative_damage" not in out.columns:
        runtime = out["runtime_hours"].to_numpy() if "runtime_hours" in out.columns else 0.0
        out["cumulative_damage"] = out["instant_damage_rate"] * runtime

    # Causal rolling means per chip
    if has_chip_id:
        grouped = out.groupby("chip_id")
        out["tj_c_roll_mean"] = grouped["tj_c"].transform(
            lambda s: s.rolling(window=rolling_window, min_periods=1).mean()
        )
        out["power_w_roll_mean"] = grouped["power_w"].transform(
            lambda s: s.rolling(window=rolling_window, min_periods=1).mean()
        )
        out["em_stress_roll_mean"] = grouped["em_stress_index"].transform(
            lambda s: s.rolling(window=rolling_window, min_periods=1).mean()
        )
    else:
        out["tj_c_roll_mean"] = out["tj_c"].rolling(window=rolling_window, min_periods=1).mean()
        out["power_w_roll_mean"] = out["power_w"].rolling(window=rolling_window, min_periods=1).mean()
        out["em_stress_roll_mean"] = out["em_stress_index"].rolling(window=rolling_window, min_periods=1).mean()

    return out


def compute_single_feature_row(
    inputs: dict[str, float],
    cumulative_damage_override: float | None = None,
) -> dict[str, float]:
    """Compute a complete feature dictionary for one operating state.

    Used by ``ChipGuardPredictor.predict_sample`` and the What-if Simulator.
    """
    voltage_v = float(inputs.get("voltage_v", config.NOMINAL_VOLTAGE_V))
    current_a = float(inputs.get("current_a", config.NOMINAL_CURRENT_A))
    ambient_temp_c = float(inputs.get("ambient_temp_c", config.NOMINAL_AMBIENT_TEMP_C))
    freq_ghz = float(inputs.get("freq_ghz", config.NOMINAL_FREQ_GHZ))
    workload_pct = float(inputs.get("workload_pct", 60.0))
    runtime_hours = float(inputs.get("runtime_hours", 0.0))
    r_theta_ja = float(inputs.get("r_theta_ja", config.NOMINAL_R_THETA_JA))
    eff_area_mm2 = float(inputs.get("eff_area_mm2", config.NOMINAL_EFF_AREA_MM2))

    stress = compute_instant_stress(
        voltage_v=voltage_v,
        current_a=current_a,
        ambient_temp_c=ambient_temp_c,
        freq_ghz=freq_ghz,
        workload_pct=workload_pct,
        r_theta_ja=r_theta_ja,
        eff_area_mm2=eff_area_mm2,
    )

    if cumulative_damage_override is not None:
        cum_damage = float(cumulative_damage_override)
    else:
        cum_damage = float(stress["instant_damage_rate"]) * max(runtime_hours, 0.0)

    row = {
        "runtime_hours": runtime_hours,
        "voltage_v": voltage_v,
        "current_a": current_a,
        "ambient_temp_c": ambient_temp_c,
        "freq_ghz": freq_ghz,
        "workload_pct": workload_pct,
        "r_theta_ja": r_theta_ja,
        "eff_area_mm2": eff_area_mm2,
        **{k: float(v) for k, v in stress.items()},
        "cumulative_damage": cum_damage,
        "tj_c_roll_mean": float(stress["tj_c"]),
        "power_w_roll_mean": float(stress["power_w"]),
        "em_stress_roll_mean": float(stress["em_stress_index"]),
    }
    return row


def compute_stress_breakdown(physics: dict[str, float]) -> list[dict[str, float | str]]:
    """Decompose instantaneous combined stress into 5 interpretable pillar percentages.

    Mirrors the exact weights in ``compute_instant_stress`` so the percentages sum to 100%.
    """
    components = [
        ("Thermal (Arrhenius)", "arrhenius_factor", 0.42 * float(physics.get("arrhenius_factor", 0.0))),
        ("Electromigration (EM)", "em_stress_index", 0.28 * float(physics.get("em_stress_index", 0.0))),
        ("Voltage Stress", "voltage_stress_factor", 0.15 * float(physics.get("voltage_stress_factor", 0.0))),
        ("Frequency Scaling", "freq_stress_factor", 0.10 * float(physics.get("freq_stress_factor", 0.0))),
        ("Workload Factor", "workload_factor", 0.05 * float(physics.get("workload_factor", 0.0))),
    ]
    total = sum(max(val, 0.0) for _, _, val in components) or 1.0

    breakdown = [
        {
            "factor": name,
            "feature": feat,
            "weighted_stress": round(max(val, 0.0), 4),
            "share_pct": round((max(val, 0.0) / total) * 100.0, 2),
        }
        for name, feat, val in components
    ]
    breakdown.sort(key=lambda x: x["share_pct"], reverse=True)
    return breakdown

