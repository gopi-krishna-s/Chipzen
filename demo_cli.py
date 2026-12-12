"""Quick terminal demo for ChipGuard AI (Member A Backend).

Demonstrates a live What-if comparison between a Normal operating state
and a High-Stress operating state using ``src.chipguard_api``.

Usage:
    python demo_cli.py
"""

from __future__ import annotations

from src import chipguard_api


def _print_header(title: str) -> None:
    print("\n" + "=" * 68)
    print(f"  {title}")
    print("=" * 68)


def main() -> None:
    baseline = {
        "voltage_v": 1.20,
        "current_a": 3.00,
        "ambient_temp_c": 42.0,
        "freq_ghz": 1.80,
        "workload_pct": 55.0,
        "runtime_hours": 100.0,
    }
    high_stress = {
        "voltage_v": 1.45,
        "current_a": 5.10,
        "ambient_temp_c": 76.0,
        "freq_ghz": 2.40,
        "workload_pct": 92.0,
        "runtime_hours": 100.0,
    }

    _print_header("CHIPGUARD AI — LIVE BACKEND DEMO")
    fleet = chipguard_api.get_fleet_overview()
    counts = fleet["pred_risk_category"].value_counts().to_dict()
    print(f"Fleet size: {len(fleet)} chips | Risk distribution (latest hour): {counts}")

    metrics = chipguard_api.get_evaluation_metrics()
    h = metrics["health_score"]
    r = metrics["rul_hours"]
    c = r["conformal"]
    clf = metrics["risk_classification"]
    print(
        f"Unseen Test Metrics (20 chips): "
        f"Health R²={h['r2']:.4f} (MAE {h['mae']:.2f}) | "
        f"RUL R²={r['r2']:.4f} (MAE {r['mae']:.1f}h) | "
        f"Conformal Cov={c['empirical_coverage']*100:.1f}% (target {c['target_coverage']*100:.0f}%) | "
        f"Risk Acc={clf['accuracy']*100:.2f}%"
    )

    sim = chipguard_api.simulate_what_if(baseline, high_stress)
    b = sim["baseline"]
    m = sim["modified"]
    d = sim["deltas"]

    _print_header("WHAT-IF COMPARISON (Normal vs. High-Stress @ 100h)")
    print(f"{'Metric':<28} {'Normal':>14} {'High-Stress':>14} {'Delta':>10}")
    print("-" * 68)
    print(f"{'Health Score (%)':<28} {b['health_score']:>13.1f}% {m['health_score']:>13.1f}% {d['health_score_delta']:>+9.1f}")
    print(f"{'Failure Risk':<28} {b['risk_category']:>14} {m['risk_category']:>14} {'CHANGED' if d['risk_changed'] else 'same':>10}")
    print(f"{'RUL Estimate (h)':<28} {b['rul_hours']:>14.1f} {m['rul_hours']:>14.1f} {d['rul_hours_delta']:>+10.1f}")
    print(
        f"{'90% Conformal Band (h)':<28} "
        f"[{b['rul_interval']['lower_hours']:.0f}, {b['rul_interval']['upper_hours']:.0f}]"
        f"{'':>4} [{m['rul_interval']['lower_hours']:.0f}, {m['rul_interval']['upper_hours']:.0f}]"
    )
    print(f"{'Electrical Power (W)':<28} {b['physics']['power_w']:>14.2f} {m['physics']['power_w']:>14.2f} {d['power_w_delta']:>+10.2f}")
    print(f"{'Junction Temp Tj (°C)':<28} {b['physics']['tj_c']:>14.1f} {m['physics']['tj_c']:>14.1f} {d['tj_c_delta']:>+10.1f}")
    print(f"{'EM Stress Index (×base)':<28} {b['physics']['em_stress_index']:>14.2f} {m['physics']['em_stress_index']:>14.2f} {d['em_stress_delta']:>+10.2f}")

    _print_header("5-PILLAR STRESS BREAKDOWN (High-Stress State)")
    for item in m["stress_breakdown"]:
        bar = "#" * int(round(item["share_pct"] / 2.5))
        print(f"  {item['factor']:<24} {item['share_pct']:>6.2f}%  {bar}")

    _print_header("TOP SMART RECOMMENDATIONS (High-Stress State)")
    for i, rec in enumerate(m["recommendations"][:4], start=1):
        print(f"  {i}. [{rec['priority']} | {rec['category']}] {rec['action']}")
        print(f"     Reason: {rec['reason']}")

    print("\nNote:", sim["disclaimer"])


if __name__ == "__main__":
    main()
