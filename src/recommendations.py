"""Smart, physics- and XAI-guided maintenance recommendation engine."""

from __future__ import annotations

from typing import Any

from . import config

DISCLAIMER = (
    "ChipGuard AI recommendations are generated from simulated telemetry and "
    "physics-inspired models. Verify against hardware specifications before field actions."
)


def generate_recommendations(
    health_score: float,
    risk_category: str,
    rul_hours: float,
    rul_lower: float,
    physics: dict[str, float],
    explanations: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    """Generate prioritized operating adjustments and maintenance actions."""
    recs: list[dict[str, str]] = []

    tj_c = float(physics.get("tj_c", 0.0))
    em_stress = float(physics.get("em_stress_index", 0.0))
    v_stress = float(physics.get("voltage_stress_factor", 1.0))
    f_stress = float(physics.get("freq_stress_factor", 1.0))
    workload = float(physics.get("workload_pct", 0.0))
    power_w = float(physics.get("power_w", 0.0))

    # 1. Urgency / Maintenance scheduling based on Risk & RUL lower bound
    if risk_category == "Critical" or health_score < config.WARNING_THRESHOLD:
        recs.append(
            {
                "priority": "High",
                "category": "Maintenance",
                "action": "Schedule immediate chip inspection and prepare replacement unit.",
                "reason": (
                    f"Health is {health_score:.1f}% (Critical) with estimated RUL "
                    f"{rul_hours:.0f} h (lower bound {rul_lower:.0f} h)."
                ),
            }
        )
    elif risk_category == "Warning" or health_score < config.HEALTHY_THRESHOLD:
        recs.append(
            {
                "priority": "Medium",
                "category": "Maintenance",
                "action": "Plan preventive maintenance during the next scheduled service window.",
                "reason": (
                    f"Health has degraded to {health_score:.1f}% (Warning); "
                    f"estimated RUL is {rul_hours:.0f} h (lower bound {rul_lower:.0f} h)."
                ),
            }
        )

    # 2. Thermal management
    if tj_c >= 105.0:
        recs.append(
            {
                "priority": "High",
                "category": "Thermal",
                "action": "Improve cooling (airflow, heatsink, or thermal interface) and reduce ambient temperature.",
                "reason": f"Estimated junction temperature Tj = {tj_c:.1f}°C is near/above the 125°C grade limit.",
            }
        )
    elif tj_c >= 90.0:
        recs.append(
            {
                "priority": "Medium",
                "category": "Thermal",
                "action": "Review thermal headroom and monitor junction temperature trend closely.",
                "reason": f"Elevated junction temperature Tj = {tj_c:.1f}°C accelerates Arrhenius aging.",
            }
        )

    # 3. Electromigration / Current density
    if em_stress >= 2.2:
        recs.append(
            {
                "priority": "High",
                "category": "Electrical",
                "action": "Reduce sustained current draw or duty cycle to limit electromigration stress.",
                "reason": f"Electromigration stress index is elevated ({em_stress:.2f}× baseline).",
            }
        )
    elif em_stress >= 1.4:
        recs.append(
            {
                "priority": "Medium",
                "category": "Electrical",
                "action": "Monitor power rail load and inspect components showing increasing current drift.",
                "reason": f"Moderate electromigration stress detected ({em_stress:.2f}× baseline, P = {power_w:.2f} W).",
            }
        )

    # 4. Voltage over-stress
    if v_stress >= 1.25:
        recs.append(
            {
                "priority": "Medium",
                "category": "Electrical",
                "action": "Evaluate lowering supply voltage closer to nominal (1.20 V) if timing margins allow.",
                "reason": f"Voltage stress factor is {v_stress:.2f}× nominal, increasing electrical & thermal wear.",
            }
        )

    # 5. Frequency / Workload derating
    if workload >= 80.0 or f_stress >= 1.22:
        recs.append(
            {
                "priority": "Medium",
                "category": "Workload",
                "action": "Evaluate a lower peak workload or dynamic frequency scaling (DVFS) policy.",
                "reason": (
                    f"High utilization ({workload:.0f}%) and frequency stress ({f_stress:.2f}× nominal) "
                    "accelerate cumulative damage."
                ),
            }
        )

    # 6. Highlight top XAI risk driver when not already covered
    if explanations:
        top_risk = next((e for e in explanations if e.get("direction") == "increases_risk"), None)
        if top_risk and len(recs) < 5:
            recs.append(
                {
                    "priority": "Low",
                    "category": "Monitoring",
                    "action": f"Track '{top_risk['label']}' as the primary degradation contributor.",
                    "reason": (
                        f"Current value ({top_risk['value']}) shifts predicted health by "
                        f"{top_risk['contribution']:+.2f} points vs. fleet median ({top_risk['baseline_median']})."
                    ),
                }
            )

    # Default healthy state recommendation
    if not recs:
        recs.append(
            {
                "priority": "Low",
                "category": "Monitoring",
                "action": "Continue routine telemetry monitoring under current operating profile.",
                "reason": f"Chip is Healthy ({health_score:.1f}%) with Tj = {tj_c:.1f}°C and low stress indicators.",
            }
        )

    # Sort High -> Medium -> Low
    order = {"High": 0, "Medium": 1, "Low": 2}
    recs.sort(key=lambda r: order.get(r["priority"], 3))
    return recs
