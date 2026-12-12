"""Recharts and Mermaid visualization builders for ChipGuard AI."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import streamlit as st

from dashboard.theme import ACCENT_BLUE, ACCENT_CYAN, ACCENT_SLATE, RISK_COLORS


def render_recharts_chart(
    spec: dict[str, Any],
    *,
    height: int = 360,
    alt: str,
) -> None:
    """Render a Recharts visualization inside a self-contained local iframe."""
    spec_json = json.dumps(spec).replace("</", "<\\/")
    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  html, body {{
    margin: 0;
    padding: 0;
    background: transparent;
    overflow: hidden;
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }}
</style>
</head>
<body>
  <div id="chart-root"></div>
  <script>
    (function () {{
      var spec = {spec_json};
      var origin = "";
      try {{
        origin = window.parent.location.origin;
      }} catch (err) {{
        origin = "";
      }}
      var src = (origin || "") + "/app/static/recharts.bundle.js";
      var script = document.createElement("script");
      script.src = src;
      script.onload = function () {{
        if (window.renderChipGuardChart) {{
          window.renderChipGuardChart("chart-root", spec);
        }}
      }};
      script.onerror = function () {{
        var root = document.getElementById("chart-root");
        if (root) {{
          root.innerHTML = "<div style='padding:12px;color:#DC2626;font-size:13px;'>Failed to load Recharts bundle.</div>";
        }}
      }};
      document.head.appendChild(script);
    }})();
  </script>
</body>
</html>"""
    st.iframe(html_doc, width="stretch", height=height, alt=alt)


def render_risk_distribution_chart(
    fleet_df: pd.DataFrame,
    thresholds: dict[str, float],
) -> None:
    """Recharts bar chart of fleet chip counts across Healthy, Warning, and Critical."""
    order = ["Healthy", "Warning", "Critical"]
    counts = fleet_df["pred_risk_category"].value_counts().reindex(order, fill_value=0)
    total = int(counts.sum()) or 1
    labels_desc = {
        "Healthy": f">= {thresholds['healthy_min']:.0f}%",
        "Warning": f"{thresholds['warning_min']:.0f}-{thresholds['healthy_min'] - 0.1:.1f}%",
        "Critical": f"< {thresholds['warning_min']:.0f}%",
    }

    data = [
        {
            "category": f"{cat} ({labels_desc[cat]})",
            "chips": int(counts[cat]),
            "label": f"{int(counts[cat])} ({int(counts[cat]) / total * 100:.0f}%)",
            "_color": RISK_COLORS[cat],
        }
        for cat in order
    ]
    spec = {
        "type": "bar",
        "title": "Fleet Risk Category Distribution",
        "subtitle": "Latest snapshot chip count per predicted risk tier",
        "layout": "horizontal",
        "xKey": "category",
        "series": [{"key": "chips", "name": "Chips", "color": ACCENT_CYAN}],
        "cellColorKey": "_color",
        "showLabels": True,
        "labelKey": "label",
        "yDomain": [0, max(int(counts.max()) + 8, 10)],
        "plotHeight": 295,
        "data": data,
    }
    render_recharts_chart(
        spec,
        height=372,
        alt="Fleet chip counts across Healthy, Warning, and Critical tiers",
    )


def render_regime_risk_breakdown_chart(fleet_df: pd.DataFrame) -> None:
    """Recharts stacked bar chart of Risk Category counts grouped by Operating Regime."""
    order = ["Healthy", "Warning", "Critical"]
    ct = (
        pd.crosstab(fleet_df["regime"], fleet_df["pred_risk_category"])
        .reindex(columns=order, fill_value=0)
    )
    data = [
        {
            "regime": str(reg),
            "Healthy": int(ct.loc[reg, "Healthy"]),
            "Warning": int(ct.loc[reg, "Warning"]),
            "Critical": int(ct.loc[reg, "Critical"]),
        }
        for reg in ct.index
    ]
    spec = {
        "type": "bar",
        "title": "Risk Breakdown by Operating Regime",
        "subtitle": "Stacked risk classification counts across stress profiles",
        "layout": "horizontal",
        "xKey": "regime",
        "series": [
            {"key": cat, "name": cat, "color": RISK_COLORS[cat], "stackId": "risk"}
            for cat in order
        ],
        "plotHeight": 295,
        "data": data,
    }
    render_recharts_chart(
        spec,
        height=372,
        alt="Stacked risk counts across Normal, High-Temp, High-Stress, and Variable-Workload regimes",
    )


def render_regime_health_distribution_chart(
    fleet_df: pd.DataFrame,
    thresholds: dict[str, float],
) -> None:
    """Recharts range + median chart of predicted health score across operating regimes."""
    regimes = sorted(fleet_df["regime"].unique().tolist())
    data = []
    for reg in regimes:
        vals = fleet_df.loc[fleet_df["regime"] == reg, "pred_health_score"]
        data.append(
            {
                "regime": reg,
                "range": [round(float(vals.min()), 2), round(float(vals.max()), 2)],
                "median": round(float(vals.median()), 2),
                "mean": round(float(vals.mean()), 2),
            }
        )

    spec = {
        "type": "composed",
        "title": "Predicted Health Score by Operating Regime",
        "subtitle": "Min–max health band with median and mean markers across regimes",
        "xKey": "regime",
        "xType": "category",
        "yDomain": [0, 105],
        "unit": "%",
        "showLegend": True,
        "areas": [
            {
                "key": "range",
                "name": "Min–Max Range",
                "fill": ACCENT_CYAN,
                "stroke": "none",
                "fillOpacity": 0.14,
            }
        ],
        "bars": [
            {"key": "mean", "name": "Mean Health", "color": "#CBD5E1", "barSize": 32}
        ],
        "lines": [
            {
                "key": "median",
                "name": "Median Health",
                "color": ACCENT_BLUE,
                "strokeWidth": 2.6,
                "dot": True,
            }
        ],
        "referenceLines": [
            {
                "y": thresholds["healthy_min"],
                "label": f"Healthy ({thresholds['healthy_min']:.0f}%)",
                "color": RISK_COLORS["Healthy"],
                "dashed": True,
            },
            {
                "y": thresholds["warning_min"],
                "label": f"Critical ({thresholds['warning_min']:.0f}%)",
                "color": RISK_COLORS["Critical"],
                "dashed": True,
            },
        ],
        "plotHeight": 295,
        "data": data,
    }
    render_recharts_chart(
        spec,
        height=372,
        alt="Predicted health score range, mean, and median by operating regime",
    )


def render_health_trajectory_chart(
    hist_df: pd.DataFrame,
    thresholds: dict[str, float],
    show_ground_truth: bool = False,
    show_lstm: bool = False,
) -> None:
    """Recharts line chart of predicted health trajectory over runtime hours."""
    data = []
    for row in hist_df.itertuples():
        item: dict[str, Any] = {
            "runtime_hours": round(float(row.runtime_hours), 1),
            "pred_health_score": round(float(row.pred_health_score), 2),
        }
        if show_ground_truth and hasattr(row, "health_score"):
            item["health_score"] = round(float(row.health_score), 2)
        if show_lstm and hasattr(row, "lstm_health_score"):
            item["lstm_health_score"] = round(float(row.lstm_health_score), 2)
        data.append(item)

    lines: list[dict[str, Any]] = [
        {
            "key": "pred_health_score",
            "name": "Predicted Health (RF)",
            "color": ACCENT_CYAN,
            "strokeWidth": 2.5,
            "dot": False,
        }
    ]
    if show_lstm and "lstm_health_score" in hist_df.columns:
        lines.append(
            {
                "key": "lstm_health_score",
                "name": "LSTM Health (no cum. dmg)",
                "color": "#9333EA",
                "strokeWidth": 2.2,
                "dashed": True,
                "dot": False,
            }
        )
    if show_ground_truth and "health_score" in hist_df.columns:
        lines.append(
            {
                "key": "health_score",
                "name": "Ground Truth Health",
                "color": ACCENT_SLATE,
                "strokeWidth": 2.0,
                "dashed": True,
                "dot": False,
            }
        )

    spec = {
        "type": "composed",
        "title": "Health Score Degradation Trajectory",
        "subtitle": "Predicted vs. threshold boundaries over operating runtime",
        "xKey": "runtime_hours",
        "xType": "number",
        "xLabel": "Runtime (hours)",
        "yDomain": [0, 105],
        "unit": "%",
        "showLegend": True,
        "lines": lines,
        "referenceLines": [
            {
                "y": thresholds["healthy_min"],
                "label": f"Healthy >= {thresholds['healthy_min']:.0f}%",
                "color": RISK_COLORS["Healthy"],
                "dashed": True,
            },
            {
                "y": thresholds["warning_min"],
                "label": f"Critical < {thresholds['warning_min']:.0f}%",
                "color": RISK_COLORS["Critical"],
                "dashed": True,
                "position": "insideBottomRight",
            },
        ],
        "plotHeight": 295,
        "data": data,
    }
    render_recharts_chart(
        spec,
        height=372,
        alt="Predicted chip health score degradation curve over runtime hours",
    )


def render_rul_conformal_chart(
    hist_df: pd.DataFrame,
    show_ground_truth: bool = False,
    show_lstm: bool = False,
) -> None:
    """Recharts area + line chart for RUL forecast with 90% conformal prediction band."""
    data = []
    for row in hist_df.itertuples():
        item: dict[str, Any] = {
            "runtime_hours": round(float(row.runtime_hours), 1),
            "pred_rul_hours": round(float(row.pred_rul_hours), 1),
            "rul_band": [
                round(float(row.pred_rul_lower), 1),
                round(float(row.pred_rul_upper), 1),
            ],
        }
        if show_ground_truth and hasattr(row, "rul_hours"):
            item["rul_hours"] = round(float(row.rul_hours), 1)
        if show_lstm and hasattr(row, "lstm_rul_hours"):
            item["lstm_rul_hours"] = round(float(row.lstm_rul_hours), 1)
        data.append(item)

    lines: list[dict[str, Any]] = [
        {
            "key": "pred_rul_hours",
            "name": "Predicted RUL (RF)",
            "color": ACCENT_BLUE,
            "strokeWidth": 2.5,
            "dot": False,
        }
    ]
    if show_lstm and "lstm_rul_hours" in hist_df.columns:
        lines.append(
            {
                "key": "lstm_rul_hours",
                "name": "LSTM RUL (no cum. dmg)",
                "color": "#9333EA",
                "strokeWidth": 2.2,
                "dashed": True,
                "dot": False,
            }
        )
    if show_ground_truth and "rul_hours" in hist_df.columns:
        lines.append(
            {
                "key": "rul_hours",
                "name": "Actual RUL",
                "color": ACCENT_SLATE,
                "strokeWidth": 2.0,
                "dashed": True,
                "dot": False,
            }
        )

    spec = {
        "type": "composed",
        "title": "RUL Forecast with 90% Conformal Uncertainty Band",
        "subtitle": "Shaded region shows split-conformal lower to upper RUL bounds",
        "xKey": "runtime_hours",
        "xType": "number",
        "xLabel": "Runtime (hours)",
        "yDomain": [0, "auto"],
        "unit": "h",
        "showLegend": True,
        "areas": [
            {
                "key": "rul_band",
                "name": "90% Conformal Interval",
                "fill": ACCENT_CYAN,
                "stroke": "none",
                "fillOpacity": 0.16,
            }
        ],
        "lines": lines,
        "plotHeight": 295,
        "data": data,
    }
    render_recharts_chart(
        spec,
        height=372,
        alt="Remaining Useful Life prediction with shaded 90% conformal interval",
    )


def render_physics_stress_charts(hist_df: pd.DataFrame) -> None:
    """Synchronized 3-panel Recharts view for Tj (125°C limit), Power, and EM Stress."""
    data = [
        {
            "runtime_hours": round(float(row.runtime_hours), 1),
            "tj_c": round(float(row.tj_c), 2),
            "power_w": round(float(row.power_w), 3),
            "em_stress_index": round(float(row.em_stress_index), 3),
        }
        for row in hist_df.itertuples()
    ]
    spec = {
        "type": "multi_composed",
        "title": "Physics-Informed Telemetry & Stress Evolution",
        "subtitle": "Synchronized junction temperature, electrical power, and electromigration trajectories",
        "xKey": "runtime_hours",
        "syncId": "physics-stress-sync",
        "panels": [
            {
                "title": "Junction Temperature Tj (°C) — 125°C Automotive Grade-1 Limit",
                "lineKey": "tj_c",
                "lineName": "Tj",
                "color": "#fa6374",
                "unit": "°C",
                "height": 145,
                "referenceLines": [
                    {
                        "y": 125.0,
                        "label": "125°C Limit",
                        "color": RISK_COLORS["Critical"],
                        "dashed": True,
                    }
                ],
            },
            {
                "title": "Electrical Power Dissipation (W)",
                "lineKey": "power_w",
                "lineName": "Power",
                "color": "#f1734f",
                "unit": "W",
                "height": 140,
            },
            {
                "title": "Electromigration (EM) Stress Index (× Nominal)",
                "lineKey": "em_stress_index",
                "lineName": "EM Stress",
                "color": ACCENT_CYAN,
                "unit": "×",
                "height": 140,
            },
        ],
        "data": data,
    }
    render_recharts_chart(
        spec,
        height=565,
        alt="Synchronized Tj, Power, and Electromigration stress trends over runtime",
    )


def render_feature_importance_chart(
    items: list[dict[str, Any]],
    title: str,
    bar_color: str = ACCENT_CYAN,
) -> None:
    """Recharts horizontal bar chart of global feature or stress-driver importances."""
    data = [
        {
            "label": str(item.get("label", item["feature"])),
            "pct": round(float(item.get("importance_pct", item.get("importance", 0.0) * 100.0)), 2),
            "pct_label": f"{float(item.get('importance_pct', item.get('importance', 0.0) * 100.0)):.2f}%",
        }
        for item in items
    ]
    max_val = max((d["pct"] for d in data), default=10.0)
    spec = {
        "type": "bar",
        "title": title,
        "layout": "vertical",
        "yKey": "label",
        "yWidth": 195,
        "xDomain": [0, round(max_val * 1.18, 2) if max_val > 0 else 10],
        "unit": "%",
        "series": [{"key": "pct", "name": "Importance", "color": bar_color}],
        "showLabels": True,
        "labelKey": "pct_label",
        "plotHeight": 325,
        "data": data,
    }
    render_recharts_chart(spec, height=385, alt=title)


def render_local_contributors_chart(contributors: list[dict[str, Any]]) -> None:
    """Recharts diverging horizontal bar chart for local XAI feature attributions."""
    data = []
    for item in contributors:
        val = round(float(item["contribution"]), 3)
        data.append(
            {
                "label": str(item.get("label", item["feature"])),
                "contribution": val,
                "val_label": f"{val:+.2f}",
                "_color": RISK_COLORS["Critical"] if val < 0 else RISK_COLORS["Healthy"],
            }
        )
    max_abs = max((abs(d["contribution"]) for d in data), default=1.0) or 1.0
    bound = round(max_abs * 1.25, 2)
    spec = {
        "type": "bar",
        "title": "Local XAI Contributors (Latest Snapshot)",
        "subtitle": "Negative contributions increase failure risk relative to baseline median",
        "layout": "vertical",
        "yKey": "label",
        "yWidth": 190,
        "xDomain": [-bound, bound],
        "series": [{"key": "contribution", "name": "Attribution", "color": ACCENT_CYAN}],
        "cellColorKey": "_color",
        "showLabels": True,
        "labelKey": "val_label",
        "referenceLines": [{"x": 0, "color": ACCENT_SLATE, "dashed": False}],
        "plotHeight": 270,
        "data": data,
    }
    render_recharts_chart(
        spec,
        height=350,
        alt="Top local explainable AI feature contributions for the selected chip",
    )


def render_confusion_matrix_heatmap(
    matrix: list[list[int]],
    labels: list[str],
) -> None:
    """Render unseen-test risk classification confusion matrix card."""
    spec = {
        "type": "heatmap",
        "title": "Test-Set Risk Confusion Matrix",
        "subtitle": "Rows show actual risk class; columns show model prediction",
        "labels": labels,
        "matrix": matrix,
    }
    render_recharts_chart(
        spec,
        height=390,
        alt="Confusion matrix for Healthy, Warning, and Critical classification on unseen test chips",
    )


def render_stress_breakdown_single_chart(breakdown: list[dict[str, Any]]) -> None:
    """Recharts horizontal 5-pillar stress breakdown bar chart."""
    data = [
        {
            "factor": str(item["factor"]),
            "share_pct": round(float(item["share_pct"]), 2),
            "label": f"{float(item['share_pct']):.1f}%",
        }
        for item in breakdown
    ]
    max_val = max((d["share_pct"] for d in data), default=50.0)
    spec = {
        "type": "bar",
        "title": "5-Pillar Physics Stress Breakdown",
        "subtitle": "Relative contribution to instantaneous damage rate (sums to 100%)",
        "layout": "vertical",
        "yKey": "factor",
        "yWidth": 175,
        "xDomain": [0, min(115.0, round(max_val * 1.22, 1))],
        "unit": "%",
        "series": [{"key": "share_pct", "name": "Stress Share", "color": ACCENT_CYAN}],
        "showLabels": True,
        "labelKey": "label",
        "plotHeight": 270,
        "data": data,
    }
    render_recharts_chart(
        spec,
        height=350,
        alt="5-pillar physics stress breakdown percentages",
    )


def render_stress_breakdown_comparison_chart(
    baseline_breakdown: list[dict[str, Any]],
    modified_breakdown: list[dict[str, Any]],
) -> None:
    """Recharts grouped bar chart comparing 5-pillar stress shares: Baseline vs. Modified."""
    pillar_order = [
        "Thermal (Arrhenius)",
        "Electromigration (EM)",
        "Voltage Stress",
        "Frequency Scaling",
        "Workload Factor",
    ]
    base_map = {item["factor"]: round(float(item["share_pct"]), 2) for item in baseline_breakdown}
    mod_map = {item["factor"]: round(float(item["share_pct"]), 2) for item in modified_breakdown}
    data = [
        {
            "factor": p,
            "Baseline": base_map.get(p, 0.0),
            "Modified": mod_map.get(p, 0.0),
        }
        for p in pillar_order
    ]
    max_y = max(
        [d["Baseline"] for d in data] + [d["Modified"] for d in data] + [50.0]
    )
    spec = {
        "type": "bar",
        "title": "5-Pillar Stress Breakdown: Baseline vs. Modified",
        "subtitle": "Comparison of physics stress allocation across operating scenarios",
        "layout": "horizontal",
        "xKey": "factor",
        "yDomain": [0, min(115.0, round(max_y * 1.2, 1))],
        "unit": "%",
        "series": [
            {"key": "Baseline", "name": "Baseline", "color": "#abb3bb"},
            {"key": "Modified", "name": "Modified", "color": ACCENT_CYAN},
        ],
        "plotHeight": 300,
        "data": data,
    }
    render_recharts_chart(
        spec,
        height=380,
        alt="Grouped comparison of 5-pillar stress breakdown between Baseline and Modified conditions",
    )


def render_chip_diagnostic_mermaid(
    chip_id: str,
    regime: str,
    tj_c: float,
    em_stress: float,
    pred_health: float,
    pred_rul: float,
    pred_risk: str,
) -> None:
    """Render a live Mermaid diagnostic flow for the selected chip."""
    diagram = f"""flowchart LR
    A["{chip_id}<br/>Regime: {regime}"] --> B["Physics Stress<br/>Tj: {tj_c:.1f} C | EM: {em_stress:.2f}x"]
    B --> C["ML Prediction<br/>Health: {pred_health:.1f}% | RUL: {pred_rul:.1f} h"]
    C --> D{{"Risk Tier<br/>{pred_risk}"}}
    D --> E["XAI + Recommendations"]"""
    st.mermaid_chart(
        diagram,
        width="stretch",
        alt=f"Diagnostic flow for {chip_id} showing stress, health prediction, and {pred_risk} risk tier",
    )


def render_architecture_mermaid() -> None:
    """Render the ChipGuard AI physics, ML, conformal, and XAI pipeline in Mermaid."""
    diagram = """flowchart LR
    T["Telemetry Inputs<br/>V, I, Ta, Freq, Workload, Runtime"] --> P["Physics Feature Engine<br/>Power, Tj, Arrhenius, Black EM, Miner Rule"]
    P --> H["Health RF Model<br/>0–100% Score"]
    P --> R["RUL RF Model<br/>Point Estimate"]
    P --> C["Risk Classifier<br/>Healthy / Warning / Critical"]
    R --> CP["Split Conformal Calibration<br/>90% Prediction Interval"]
    H --> X["XAI Sensitivity / SHAP<br/>Global & Local Drivers"]
    X --> REC["Smart Recommendations"]
    CP --> REC
    C --> REC"""
    st.mermaid_chart(
        diagram,
        width="stretch",
        alt="ChipGuard AI end-to-end architecture from telemetry through physics features, ML models, conformal uncertainty, and XAI recommendations",
    )


def render_what_if_mermaid(
    base_risk: str,
    mod_risk: str,
    deltas: dict[str, Any],
) -> None:
    """Render a live Mermaid sensitivity impact graph for the What-if Simulator."""
    transition = (
        f"Risk Shift: {base_risk} to {mod_risk}"
        if deltas.get("risk_changed")
        else f"Risk Unchanged: {mod_risk}"
    )
    diagram = f"""flowchart LR
    B["Baseline Operating Point<br/>Risk: {base_risk}"] --> S["Modified Controls<br/>dP: {deltas['power_w_delta']:+.2f} W | dTj: {deltas['tj_c_delta']:+.1f} C | dEM: {deltas['em_stress_delta']:+.3f}x"]
    S --> O["Model Outcome<br/>dHealth: {deltas['health_score_delta']:+.2f}% | dRUL: {deltas['rul_hours_delta']:+.1f} h"]
    O --> R["{transition}"]"""
    st.mermaid_chart(
        diagram,
        width="stretch",
        alt="What-if simulation flow from baseline to modified physics deltas and risk outcome",
    )
