"""Closed-loop auto-diagnosis and self-healing correction engine for ChipGuard AI.

When a chip is flagged as Warning or Critical (or under excessive thermal /
electrical stress), this module diagnoses the dominant physical bottleneck and
searches safe DVFS (voltage/frequency), workload throttling, and cooling targets
to minimize ``instant_damage_rate`` and extend remaining useful life.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import config
from .physics_features import compute_instant_stress

MIN_VIABLE_VOLTAGE_V = 1.05
MIN_VIABLE_FREQ_GHZ = 1.00
MIN_VIABLE_WORKLOAD_PCT = 35.0
SAFE_COOLING_AMBIENT_C = 42.0
EXHAUSTED_HEALTH_THRESHOLD = 15.0  # Below 15% silicon wear is irreversible -> failover


def _estimate_scaled_current(
    base_inputs: dict[str, float],
    new_v: float,
    new_f: float,
    new_w: float,
) -> float:
    """Estimate resulting active current when DVFS & workload are adjusted."""
    v0 = max(float(base_inputs.get("voltage_v", config.NOMINAL_VOLTAGE_V)), 0.5)
    f0 = max(float(base_inputs.get("freq_ghz", config.NOMINAL_FREQ_GHZ)), 0.2)
    w0 = max(float(base_inputs.get("workload_pct", 50.0)), 10.0)
    i0 = float(base_inputs.get("current_a", config.NOMINAL_CURRENT_A))

    # Static leakage (~20%) + dynamic switching current (~80%, proportional to V * f^0.7 * W^0.5)
    leakage = 0.20 * i0 * (new_v / v0)
    dynamic = 0.80 * i0 * (new_v / v0) * ((new_f / f0) ** 0.70) * ((new_w / w0) ** 0.50)
    return float(np.clip(leakage + dynamic, 0.90, 7.50))


def _diagnose_root_causes(
    inputs: dict[str, float],
    physics: dict[str, float],
    health_score: float | None = None,
) -> list[str]:
    """Identify the primary physical stress drivers triggering remediation."""
    causes: list[str] = []
    if health_score is not None and health_score < EXHAUSTED_HEALTH_THRESHOLD:
        causes.append(f"End-of-life cumulative silicon wear (Health {health_score:.1f}% < 15%)")
    if float(physics["tj_c"]) >= 90.0:
        causes.append(f"Thermal over-temperature (Tj = {float(physics['tj_c']):.1f}°C)")
    if float(physics["em_stress_index"]) >= 1.4:
        causes.append(f"High electromigration stress ({float(physics['em_stress_index']):.2f}× baseline)")
    if float(inputs.get("voltage_v", config.NOMINAL_VOLTAGE_V)) > 1.25:
        causes.append(f"Supply over-voltage ({float(inputs['voltage_v']):.2f} V > 1.25 V)")
    if float(inputs.get("workload_pct", 50.0)) >= 75.0 or float(inputs.get("freq_ghz", 1.8)) >= 2.1:
        causes.append(
            f"Heavy compute/clock load ({float(inputs.get('freq_ghz', 1.8)):.2f} GHz @ "
            f"{float(inputs.get('workload_pct', 50.0)):.0f}%)"
        )
    if not causes:
        causes.append("Cumulative aging under sustained nominal stress")
    return causes


def find_optimal_correction(
    inputs: dict[str, float],
    current_health: float | None = None,
    target_tj_c: float = 85.0,
    target_em_index: float = 1.35,
) -> dict[str, Any]:
    """Automatically search for the best operating correction to stabilize a chip.

    Strategy:
    - Evaluates candidate DVFS (voltage, frequency), workload throttling, and
      cooling (ambient temp reduction) policies.
    - Prefers the highest-throughput policy that keeps ``Tj <= target_tj_c`` and
      ``em_stress_index <= target_em_index``. If no policy meets both targets,
      selects the candidate with minimum ``instant_damage_rate``.
    - If ``current_health < 15%``, triggers emergency limp-mode + hot-swap failover
      because accumulated physical wear cannot be undone by software alone.
    """
    r_th = float(inputs.get("r_theta_ja", config.NOMINAL_R_THETA_JA))
    area = float(inputs.get("eff_area_mm2", config.NOMINAL_EFF_AREA_MM2))

    v_cur = float(inputs.get("voltage_v", config.NOMINAL_VOLTAGE_V))
    i_cur = float(inputs.get("current_a", config.NOMINAL_CURRENT_A))
    t_cur = float(inputs.get("ambient_temp_c", config.NOMINAL_AMBIENT_TEMP_C))
    f_cur = float(inputs.get("freq_ghz", config.NOMINAL_FREQ_GHZ))
    w_cur = float(inputs.get("workload_pct", 60.0))
    runtime_h = float(inputs.get("runtime_hours", 100.0))

    before_stress = {
        k: float(v)
        for k, v in compute_instant_stress(
            voltage_v=v_cur,
            current_a=i_cur,
            ambient_temp_c=t_cur,
            freq_ghz=f_cur,
            workload_pct=w_cur,
            r_theta_ja=r_th,
            eff_area_mm2=area,
        ).items()
    }

    root_causes = _diagnose_root_causes(inputs, before_stress, current_health)

    # Already healthy and low-stress? Still allow forced optimization if requested,
    # but flag when no corrective action is strictly required.
    needs_correction = (
        (current_health is not None and current_health < config.HEALTHY_THRESHOLD)
        or before_stress["tj_c"] >= 90.0
        or before_stress["em_stress_index"] >= 1.4
        or v_cur > 1.28
    )

    v_candidates = sorted({round(v, 2) for v in np.linspace(min(v_cur, MIN_VIABLE_VOLTAGE_V), v_cur, 5)})
    f_candidates = sorted({round(f, 2) for f in np.linspace(min(f_cur, MIN_VIABLE_FREQ_GHZ), f_cur, 5)})
    w_candidates = sorted({round(w, 0) for w in np.linspace(min(w_cur, MIN_VIABLE_WORKLOAD_PCT), w_cur, 4)})
    t_candidates = sorted({round(min(t_cur, SAFE_COOLING_AMBIENT_C), 1), round(t_cur, 1)})

    best_safe: dict[str, Any] | None = None
    best_fallback: dict[str, Any] | None = None

    for v in v_candidates:
        for f in f_candidates:
            for w in w_candidates:
                for t_amb in t_candidates:
                    i_new = _estimate_scaled_current(inputs, v, f, w)
                    st = {
                        k: float(val)
                        for k, val in compute_instant_stress(
                            voltage_v=v,
                            current_a=i_new,
                            ambient_temp_c=t_amb,
                            freq_ghz=f,
                            workload_pct=w,
                            r_theta_ja=r_th,
                            eff_area_mm2=area,
                        ).items()
                    }
                    # Higher throughput score is better among equally safe points
                    throughput = (f / max(f_cur, 0.1)) * (w / max(w_cur, 1.0))
                    cooling_penalty = 0.05 if t_amb < t_cur else 0.0
                    utility = throughput - cooling_penalty

                    candidate = {
                        "inputs": {
                            "voltage_v": v,
                            "current_a": round(i_new, 3),
                            "ambient_temp_c": t_amb,
                            "freq_ghz": f,
                            "workload_pct": w,
                            "runtime_hours": runtime_h,
                            "r_theta_ja": r_th,
                            "eff_area_mm2": area,
                        },
                        "stress": st,
                        "utility": utility,
                    }

                    if st["tj_c"] <= target_tj_c and st["em_stress_index"] <= target_em_index:
                        if (
                            best_safe is None
                            or (candidate["utility"], -st["instant_damage_rate"])
                            > (best_safe["utility"], -best_safe["stress"]["instant_damage_rate"])
                        ):
                            best_safe = candidate

                    if (
                        best_fallback is None
                        or st["instant_damage_rate"] < best_fallback["stress"]["instant_damage_rate"]
                    ):
                        best_fallback = candidate

    chosen = best_safe if best_safe is not None else best_fallback
    assert chosen is not None

    # If silicon is exhausted (<15% health), select minimum-stress limp mode for safe failover
    if current_health is not None and current_health < EXHAUSTED_HEALTH_THRESHOLD:
        chosen = best_fallback
        status = "failover_required"
    elif not needs_correction:
        status = "healthy_no_action"
    else:
        status = "auto_corrected"

    after_in = chosen["inputs"]
    after_stress = chosen["stress"]

    # Calculate damage rate reduction & physics-projected remaining hours
    dmg_before = max(before_stress["instant_damage_rate"], 1e-9)
    dmg_after = max(after_stress["instant_damage_rate"], 1e-9)
    damage_reduction_pct = round(((dmg_before - dmg_after) / dmg_before) * 100.0, 2)

    health_frac = max(float(current_health) / 100.0, 0.01) if current_health is not None else 0.65
    proj_rul_before = round((health_frac * config.NOMINAL_LIFE_BUDGET) / dmg_before, 1)
    proj_rul_after = round((health_frac * config.NOMINAL_LIFE_BUDGET) / dmg_after, 1)
    rul_extension_h = round(proj_rul_after - proj_rul_before, 1)

    actions: list[str] = []
    if after_in["voltage_v"] < v_cur - 0.01:
        actions.append(f"DVFS Voltage Scale: {v_cur:.2f} V → {after_in['voltage_v']:.2f} V")
    if after_in["freq_ghz"] < f_cur - 0.02:
        actions.append(f"Clock Frequency Step-Down: {f_cur:.2f} GHz → {after_in['freq_ghz']:.2f} GHz")
    if after_in["workload_pct"] < w_cur - 1.0:
        actions.append(f"Workload Throttle: {w_cur:.0f}% → {after_in['workload_pct']:.0f}%")
    if after_in["ambient_temp_c"] < t_cur - 0.5:
        actions.append(f"Active Cooling / Fan Boost: {t_cur:.1f}°C → {after_in['ambient_temp_c']:.1f}°C")
    if status == "failover_required":
        actions.append("Trigger Hot-Swap Failover & Schedule Unit Replacement (irreversible wear)")
    if not actions:
        actions.append("Operating point already within safe thermal and electrical envelope")

    return {
        "status": status,
        "root_causes": root_causes,
        "actions_taken": actions,
        "before": {
            "inputs": {
                "voltage_v": round(v_cur, 3),
                "current_a": round(i_cur, 3),
                "ambient_temp_c": round(t_cur, 2),
                "freq_ghz": round(f_cur, 3),
                "workload_pct": round(w_cur, 1),
                "runtime_hours": round(runtime_h, 1),
            },
            "power_w": round(before_stress["power_w"], 3),
            "tj_c": round(before_stress["tj_c"], 2),
            "em_stress_index": round(before_stress["em_stress_index"], 3),
            "instant_damage_rate": round(dmg_before, 6),
            "projected_rul_hours": proj_rul_before,
        },
        "after": {
            "inputs": after_in,
            "power_w": round(after_stress["power_w"], 3),
            "tj_c": round(after_stress["tj_c"], 2),
            "em_stress_index": round(after_stress["em_stress_index"], 3),
            "instant_damage_rate": round(dmg_after, 6),
            "projected_rul_hours": proj_rul_after,
        },
        "impact": {
            "tj_c_drop": round(before_stress["tj_c"] - after_stress["tj_c"], 2),
            "power_w_drop": round(before_stress["power_w"] - after_stress["power_w"], 3),
            "em_stress_drop": round(before_stress["em_stress_index"] - after_stress["em_stress_index"], 3),
            "damage_reduction_pct": damage_reduction_pct,
            "projected_rul_gain_hours": rul_extension_h,
            "life_extension_factor": round(dmg_before / dmg_after, 2),
        },
    }
