"""Page renderers for the 4 ChipGuard AI Streamlit views."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from dashboard.charts import (
    render_architecture_mermaid,
    render_chip_diagnostic_mermaid,
    render_confusion_matrix_heatmap,
    render_feature_importance_chart,
    render_health_trajectory_chart,
    render_local_contributors_chart,
    render_physics_stress_charts,
    render_regime_health_distribution_chart,
    render_regime_risk_breakdown_chart,
    render_risk_distribution_chart,
    render_rul_conformal_chart,
    render_stress_breakdown_comparison_chart,
    render_stress_breakdown_single_chart,
    render_what_if_mermaid,
)
from dashboard.data_access import (
    cached_chip_history,
    cached_chip_history_with_lstm,
    cached_chip_ids,
    cached_evaluation_metrics,
    cached_feature_importance,
    cached_fleet_overview,
    cached_input_ranges,
    cached_lstm_benchmark,
    cached_predict_sample,
    cached_risk_thresholds,
    cached_sample_upload_csv_bytes,
    cached_stress_driver_importance,
    fetch_remediation_history,
    run_auto_remediate_chip,
    run_auto_remediate_fleet,
    run_find_optimal_correction,
    run_ingest_chip_file,
    run_remediate_uploaded_chip_row,
    run_what_if,
)
from dashboard.theme import (
    ACCENT_BLUE,
    ACCENT_CYAN,
    PRIORITY_COLORS,
    RISK_COLORS,
    kpi_card_html,
    priority_badge_html,
    risk_badge_html,
    risk_color,
)

SIMULATOR_PARAM_KEYS: tuple[str, ...] = (
    "voltage_v",
    "current_a",
    "ambient_temp_c",
    "freq_ghz",
    "workload_pct",
    "runtime_hours",
)


def _render_recommendations(recommendations: list[dict[str, str]]) -> None:
    """Render prioritized recommendation cards with High / Medium / Low badges."""
    if not recommendations:
        st.info("No immediate reliability actions triggered for this operating point.")
        return

    for rec in recommendations:
        priority = rec.get("priority", "Low")
        border_color = PRIORITY_COLORS.get(priority, ACCENT_CYAN)
        badge = priority_badge_html(priority)
        category = rec.get("category", "General")
        action = rec.get("action", "")
        reason = rec.get("reason", "")
        st.markdown(
            f'<div class="cg-rec-card" style="border-left-color:{border_color};">'
            f'<div style="margin-bottom:0.35rem;">{badge} '
            f'<span style="color:#6c757d; font-size:0.82rem; font-weight:600; margin-left:0.4rem;">'
            f'{category}</span></div>'
            f'<div style="color:#343a40; font-weight:600; font-size:0.95rem;">{action}</div>'
            f'<div style="color:#6c757d; font-size:0.86rem; margin-top:0.2rem;">{reason}</div>'
            "</div>",
            unsafe_allow_html=True,
        )


def _render_disclaimer(text: str) -> None:
    """Render a styled software-simulation disclaimer banner."""
    st.markdown(
        f'<div class="cg-disclaimer"><strong>Simulation Notice:</strong> {text}</div>',
        unsafe_allow_html=True,
    )


def _style_risk_cell(val: Any) -> str:
    """Pandas Styler cell color helper for risk category text."""
    color = RISK_COLORS.get(str(val), "#343a40")
    return f"color: {color}; font-weight: 700;"


def _build_sliders_from_ranges(
    ranges: dict[str, dict[str, Any]],
    keys: tuple[str, ...],
    key_prefix: str,
    defaults_override: dict[str, float] | None = None,
) -> dict[str, float]:
    """Generate Streamlit sliders directly from API input range metadata."""
    values: dict[str, float] = {}
    for param in keys:
        meta = ranges[param]
        default_val = float(
            defaults_override[param] if defaults_override and param in defaults_override else meta["default"]
        )
        min_val = float(meta["min"])
        max_val = float(meta["max"])
        step_val = float(meta["step"])
        clamped = min(max(default_val, min_val), max_val)
        values[param] = float(
            st.slider(
                label=str(meta["label"]),
                min_value=min_val,
                max_value=max_val,
                value=clamped,
                step=step_val,
                key=f"{key_prefix}_{param}",
            )
        )
    return values


# ---------------------------------------------------------------------------
# Page 1: Overview Dashboard
# ---------------------------------------------------------------------------
def render_overview_page() -> None:
    """Render fleet-wide health KPIs, risk/regime charts, and filterable table."""
    fleet_df = cached_fleet_overview()
    thresholds = cached_risk_thresholds()

    total_chips = len(fleet_df)
    risk_counts = fleet_df["pred_risk_category"].value_counts()
    healthy_cnt = int(risk_counts.get("Healthy", 0))
    warning_cnt = int(risk_counts.get("Warning", 0))
    critical_cnt = int(risk_counts.get("Critical", 0))
    avg_health = float(fleet_df["pred_health_score"].mean()) if total_chips else 0.0

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.markdown(
            kpi_card_html("Total Chips", f"{total_chips}", "Simulated fleet units", ACCENT_CYAN),
            unsafe_allow_html=True,
        )
    with c2:
        pct = healthy_cnt / max(total_chips, 1) * 100
        st.markdown(
            kpi_card_html(
                "Healthy",
                f"{healthy_cnt}",
                f"{pct:.1f}% (>= {thresholds['healthy_min']:.0f}%)",
                RISK_COLORS["Healthy"],
            ),
            unsafe_allow_html=True,
        )
    with c3:
        pct = warning_cnt / max(total_chips, 1) * 100
        st.markdown(
            kpi_card_html(
                "Warning",
                f"{warning_cnt}",
                f"{pct:.1f}% ({thresholds['warning_min']:.0f}–{thresholds['healthy_min'] - 0.1:.1f}%)",
                RISK_COLORS["Warning"],
            ),
            unsafe_allow_html=True,
        )
    with c4:
        pct = critical_cnt / max(total_chips, 1) * 100
        st.markdown(
            kpi_card_html(
                "Critical",
                f"{critical_cnt}",
                f"{pct:.1f}% (< {thresholds['warning_min']:.0f}%)",
                RISK_COLORS["Critical"],
            ),
            unsafe_allow_html=True,
        )
    with c5:
        avg_color = (
            RISK_COLORS["Healthy"]
            if avg_health >= thresholds["healthy_min"]
            else (RISK_COLORS["Warning"] if avg_health >= thresholds["warning_min"] else RISK_COLORS["Critical"])
        )
        st.markdown(
            kpi_card_html("Avg Predicted Health", f"{avg_health:.1f}%", "Latest fleet snapshot", avg_color),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    col_left, col_right = st.columns(2)
    with col_left:
        render_risk_distribution_chart(fleet_df, thresholds)
    with col_right:
        render_regime_risk_breakdown_chart(fleet_df)

    render_regime_health_distribution_chart(fleet_df, thresholds)

    st.subheader("Fleet Telemetry & Reliability Triage Table")
    f_col1, f_col2 = st.columns(2)
    all_regimes = sorted(fleet_df["regime"].unique().tolist())
    all_risks = [r for r in ("Critical", "Warning", "Healthy") if r in fleet_df["pred_risk_category"].unique()]
    with f_col1:
        selected_regimes = st.multiselect(
            "Filter by Operating Regime",
            options=all_regimes,
            default=all_regimes,
        )
    with f_col2:
        selected_risks = st.multiselect(
            "Filter by Predicted Risk Category",
            options=["Critical", "Warning", "Healthy"],
            default=all_risks or ["Critical", "Warning", "Healthy"],
        )

    filtered = fleet_df[
        fleet_df["regime"].isin(selected_regimes)
        & fleet_df["pred_risk_category"].isin(selected_risks)
    ].sort_values("pred_health_score", ascending=True)

    display_cols = [
        "chip_id",
        "regime",
        "pred_risk_category",
        "pred_health_score",
        "health_score",
        "pred_rul_hours",
        "pred_rul_lower",
        "pred_rul_upper",
        "tj_c",
        "power_w",
        "em_stress_index",
        "runtime_hours",
    ]
    display_df = filtered[[c for c in display_cols if c in filtered.columns]].copy()
    st.caption(f"Showing {len(display_df)} of {total_chips} chips (sorted by lowest predicted health first).")

    styled = display_df.style.map(_style_risk_cell, subset=["pred_risk_category"]).format(
        {
            "pred_health_score": "{:.1f}%",
            "health_score": "{:.1f}%",
            "pred_rul_hours": "{:.1f} h",
            "pred_rul_lower": "{:.1f} h",
            "pred_rul_upper": "{:.1f} h",
            "tj_c": "{:.1f} °C",
            "power_w": "{:.2f} W",
            "em_stress_index": "{:.2f}×",
            "runtime_hours": "{:.0f} h",
        }
    )
    st.dataframe(styled, width="stretch", hide_index=True, height=400)


# ---------------------------------------------------------------------------
# Page 2: Individual Chip Analysis
# ---------------------------------------------------------------------------
def render_chip_analysis_page() -> None:
    """Render single-chip trajectories, conformal RUL, physics stress, XAI, and auto-remediation."""
    chip_ids = cached_chip_ids()
    thresholds = cached_risk_thresholds()

    up_res = st.session_state.get("uploaded_analysis")
    uploaded_df = up_res["scored_df"] if up_res is not None else None
    uploaded_options = (
        [f"Uploaded: {cid}" for cid in up_res["chip_ids"]]
        if up_res is not None
        else []
    )
    all_chip_options = uploaded_options + chip_ids

    top_c1, top_c2 = st.columns([1.2, 2.8])
    with top_c1:
        selected_option = st.selectbox(
            "Select Chip ID", options=all_chip_options, index=0, key="analysis_chip_id"
        )

    is_uploaded = selected_option.startswith("Uploaded: ") and uploaded_df is not None
    selected_chip = selected_option.replace("Uploaded: ", "", 1) if is_uploaded else selected_option

    lstm_bench = cached_lstm_benchmark()
    t1, t2, t3 = st.columns(3)
    with t1:
        show_gt_health = st.checkbox(
            "Overlay ground-truth Health Score",
            value=not is_uploaded,
            disabled=is_uploaded,
        )
    with t2:
        show_gt_rul = st.checkbox("Overlay ground-truth RUL", value=False, disabled=is_uploaded)
    with t3:
        show_lstm = st.checkbox(
            "Overlay LSTM sequence model (no cumulative_damage)",
            value=False,
            disabled=(lstm_bench is None) or is_uploaded,
        )

    if is_uploaded and uploaded_df is not None:
        hist_df = (
            uploaded_df[uploaded_df["chip_id"] == selected_chip]
            .sort_values("runtime_hours")
            .reset_index(drop=True)
        )
    else:
        hist_df = (
            cached_chip_history_with_lstm(selected_chip)
            if show_lstm
            else cached_chip_history(selected_chip)
        )

    max_idx = max(0, len(hist_df) - 1)
    hour_idx = st.slider(
        "Inspect Operating Hour Index (for Snapshot Diagnostics & Auto-Remediation)",
        min_value=0,
        max_value=max_idx,
        value=max_idx,
        key="analysis_hour_idx",
    )
    latest = hist_df.iloc[hour_idx]
    regime = str(latest.get("regime", "Custom"))
    pred_risk = str(latest["pred_risk_category"])
    pred_health = float(latest["pred_health_score"])
    pred_rul = float(latest["pred_rul_hours"])
    rul_low = float(latest["pred_rul_lower"])
    rul_high = float(latest["pred_rul_upper"])

    with top_c2:
        st.markdown(
            f"<div style='padding-top:1.35rem;'>"
            f"{risk_badge_html(pred_risk, f'Health {pred_health:.1f}%')} "
            f"<span class='cg-badge' style='color:#5b5094; background:#e1dfef; "
            f"border:1px solid #b0cce6; margin-left:0.35rem;'>Regime: {regime}</span>"
            f"<span class='cg-badge' style='color:#3373ad; background:#d7e6f2; "
            f"border:1px solid #b0cce6; margin-left:0.35rem;'>"
            f"RUL: {pred_rul:.1f} h (90% CI: {rul_low:.1f}–{rul_high:.1f} h)</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.markdown(
            kpi_card_html("Runtime", f"{float(latest['runtime_hours']):.0f} h", "Latest telemetry", ACCENT_CYAN),
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            kpi_card_html(
                "Predicted Health",
                f"{pred_health:.1f}%",
                f"Risk: {pred_risk}",
                risk_color(pred_risk),
            ),
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            kpi_card_html(
                "Predicted RUL",
                f"{pred_rul:.1f} h",
                f"90% CI: [{rul_low:.0f}, {rul_high:.0f}] h",
                ACCENT_BLUE,
            ),
            unsafe_allow_html=True,
        )
    with k4:
        tj_val = float(latest["tj_c"])
        tj_color = RISK_COLORS["Critical"] if tj_val >= 125.0 else (RISK_COLORS["Warning"] if tj_val >= 105.0 else ACCENT_CYAN)
        st.markdown(
            kpi_card_html("Junction Temp Tj", f"{tj_val:.1f} °C", "Limit: 125.0 °C", tj_color),
            unsafe_allow_html=True,
        )
    with k5:
        st.markdown(
            kpi_card_html(
                "Power / EM Stress",
                f"{float(latest['power_w']):.2f} W",
                f"EM Index: {float(latest['em_stress_index']):.2f}×",
                ACCENT_CYAN,
            ),
            unsafe_allow_html=True,
        )

    ch1, ch2 = st.columns(2)
    with ch1:
        render_health_trajectory_chart(
            hist_df, thresholds, show_ground_truth=show_gt_health, show_lstm=show_lstm
        )
    with ch2:
        render_rul_conformal_chart(hist_df, show_ground_truth=show_gt_rul, show_lstm=show_lstm)

    render_physics_stress_charts(hist_df)

    # Latest telemetry row inference for XAI, 5-pillar stress breakdown, and recommendations
    latest_inputs = {
        "voltage_v": float(latest["voltage_v"]),
        "current_a": float(latest["current_a"]),
        "ambient_temp_c": float(latest["ambient_temp_c"]),
        "freq_ghz": float(latest["freq_ghz"]),
        "workload_pct": float(latest["workload_pct"]),
        "runtime_hours": float(latest["runtime_hours"]),
        "r_theta_ja": float(latest["r_theta_ja"]),
        "eff_area_mm2": float(latest["eff_area_mm2"]),
    }
    cum_override = float(latest["cumulative_damage"]) if "cumulative_damage" in hist_df.columns else None
    sample_pred = cached_predict_sample(
        inputs_items=tuple(sorted(latest_inputs.items())),
        cumulative_damage_override=cum_override,
        top_k_explanations=6,
    )

    st.subheader(f"Latest Snapshot Diagnostics — {selected_chip}")
    render_chip_diagnostic_mermaid(
        chip_id=selected_chip,
        regime=regime,
        tj_c=float(latest["tj_c"]),
        em_stress=float(latest["em_stress_index"]),
        pred_health=pred_health,
        pred_rul=pred_rul,
        pred_risk=pred_risk,
    )

    diag_l, diag_r = st.columns(2)
    with diag_l:
        render_stress_breakdown_single_chart(sample_pred["stress_breakdown"])
    with diag_r:
        render_local_contributors_chart(sample_pred["top_contributors"])

    st.markdown("#### Recommended Actions")
    _render_recommendations(sample_pred["recommendations"])

    st.divider()
    st.subheader(f"Auto-Remediation & Self-Healing — {selected_chip}")
    st.caption(
        "Automatically diagnoses physical stress root causes at the selected operating hour, "
        "searches optimal DVFS / workload / cooling adjustments, and logs the correction."
    )
    if st.button(
        f"Auto-Diagnose & Self-Heal {selected_chip}",
        key="chip_page_remediate_btn",
        type="primary",
        icon=":material/build:",
    ):
        if is_uploaded:
            rem_res = run_remediate_uploaded_chip_row(latest.to_dict(), auto_apply=True)
        else:
            rem_res = run_auto_remediate_chip(
                chip_id=selected_chip,
                auto_apply=True,
                hour_index=hour_idx,
            )
        st.session_state["chip_page_remediation"] = rem_res

    rem_res = st.session_state.get("chip_page_remediation")
    if rem_res is not None and rem_res["chip_id"] == selected_chip:
        st.markdown(
            f"**Outcome:** `{rem_res['status']}` · **Storage:** `{rem_res['storage_mode']}`"
        )
        rm1, rm2, rm3, rm4 = st.columns(4)
        with rm1:
            st.markdown(
                kpi_card_html(
                    "Corrected Tj",
                    f"{rem_res['after']['tj_c']:.1f} °C",
                    f"{-rem_res['impact']['tj_c_drop']:+.1f} °C vs before",
                    RISK_COLORS["Healthy"],
                ),
                unsafe_allow_html=True,
            )
        with rm2:
            st.markdown(
                kpi_card_html(
                    "Corrected Power",
                    f"{rem_res['after']['power_w']:.2f} W",
                    f"{-rem_res['impact']['power_w_drop']:+.2f} W vs before",
                    ACCENT_CYAN,
                ),
                unsafe_allow_html=True,
            )
        with rm3:
            st.markdown(
                kpi_card_html(
                    "Damage Rate Cut",
                    f"{rem_res['impact']['damage_reduction_pct']:.1f}%",
                    f"{rem_res['impact']['life_extension_factor']:.1f}× life extension",
                    ACCENT_BLUE,
                ),
                unsafe_allow_html=True,
            )
        with rm4:
            st.markdown(
                kpi_card_html(
                    "Projected RUL",
                    f"{rem_res['after']['projected_rul_hours']:.0f} h",
                    f"+{rem_res['impact']['projected_rul_gain_hours']:.0f} h gain",
                    RISK_COLORS["Healthy"],
                ),
                unsafe_allow_html=True,
            )
        rc_l, rc_r = st.columns(2)
        with rc_l:
            st.markdown("**Root Causes Diagnosed:**")
            for cause in rem_res["root_causes"]:
                st.write(f"- {cause}")
        with rc_r:
            st.markdown("**Applied Corrections:**")
            for act in rem_res["actions_taken"]:
                st.write(f"- {act}")

    _render_disclaimer(sample_pred["disclaimer"])


# ---------------------------------------------------------------------------
# Page 3: AI Explanation & Model Evaluation
# ---------------------------------------------------------------------------
def render_xai_evaluation_page() -> None:
    """Render global XAI feature importances and unseen test-chip model evaluation."""
    global_imp = cached_feature_importance(top_k=10)
    stress_imp = cached_stress_driver_importance(top_k=10)
    metrics = cached_evaluation_metrics()

    st.subheader("System Architecture & Explainability Flow")
    render_architecture_mermaid()

    st.subheader("Global Explainability (SHAP / Model Sensitivity)")
    c1, c2 = st.columns(2)
    with c1:
        render_feature_importance_chart(
            global_imp,
            title="Top 10 Global Features — Full Health Model",
            bar_color=ACCENT_CYAN,
        )
        st.caption(
            "Full Health Model importance reflects Miner's cumulative damage and operating history."
        )
    with c2:
        render_feature_importance_chart(
            stress_imp,
            title="Top 10 Operating-Stress Drivers (Excl. Cumulative Damage & Runtime)",
            bar_color=ACCENT_BLUE,
        )
        st.caption(
            "Operating-stress view isolates actionable thermal, electromigration, and electrical stress drivers."
        )

    st.divider()
    st.subheader("Per-Chip & Chip Design AI Explanation")
    st.caption(
        "Inspect local AI feature attributions, 5-pillar physics stress breakdown, and tailored "
        "recommendations for any individual chip (fleet or uploaded) or custom chip package design."
    )

    tab_by_chip, tab_by_design = st.tabs(
        ["Explain Specific Chip (Fleet & Uploaded)", "Explain by Chip Design & Package Geometry"]
    )

    with tab_by_chip:
        fleet_chips = cached_chip_ids()
        up_res = st.session_state.get("uploaded_analysis")
        uploaded_df = up_res["scored_df"] if up_res is not None else None
        uploaded_ids = (
            [f"Uploaded: {cid}" for cid in up_res["chip_ids"]]
            if up_res is not None
            else []
        )
        all_options = uploaded_ids + fleet_chips
        sel_option = st.selectbox("Select Chip to Explain", all_options, key="xai_chip_select")

        if sel_option.startswith("Uploaded: ") and uploaded_df is not None:
            raw_cid = sel_option.replace("Uploaded: ", "", 1)
            chip_hist = (
                uploaded_df[uploaded_df["chip_id"] == raw_cid]
                .sort_values("runtime_hours")
                .reset_index(drop=True)
            )
        else:
            raw_cid = sel_option
            chip_hist = cached_chip_history(raw_cid)

        max_h_idx = max(0, len(chip_hist) - 1)
        h_idx = st.slider(
            "Operating Hour Snapshot",
            min_value=0,
            max_value=max_h_idx,
            value=max_h_idx,
            key="xai_chip_hour_idx",
        )
        snap = chip_hist.iloc[h_idx]
        snap_inputs = {
            "voltage_v": float(snap["voltage_v"]),
            "current_a": float(snap["current_a"]),
            "ambient_temp_c": float(snap["ambient_temp_c"]),
            "freq_ghz": float(snap["freq_ghz"]),
            "workload_pct": float(snap["workload_pct"]),
            "runtime_hours": float(snap["runtime_hours"]),
            "r_theta_ja": float(snap["r_theta_ja"]),
            "eff_area_mm2": float(snap["eff_area_mm2"]),
        }
        cum_ov = float(snap["cumulative_damage"]) if "cumulative_damage" in chip_hist.columns else None
        chip_pred = cached_predict_sample(
            inputs_items=tuple(sorted(snap_inputs.items())),
            cumulative_damage_override=cum_ov,
            top_k_explanations=6,
        )

        xk1, xk2, xk3, xk4 = st.columns(4)
        with xk1:
            st.markdown(
                kpi_card_html(
                    f"{raw_cid} Health",
                    f"{chip_pred['health_score']:.1f}%",
                    f"Regime: {snap.get('regime', 'Custom')} @ {snap['runtime_hours']:.0f} h",
                    risk_color(chip_pred["risk_category"]),
                ),
                unsafe_allow_html=True,
            )
        with xk2:
            ri = chip_pred["rul_interval"]
            st.markdown(
                kpi_card_html(
                    "RUL (90% Conformal CI)",
                    f"{chip_pred['rul_hours']:.0f} h",
                    f"[{ri['lower_hours']:.0f}, {ri['upper_hours']:.0f}] h",
                    ACCENT_BLUE,
                ),
                unsafe_allow_html=True,
            )
        with xk3:
            st.markdown(
                kpi_card_html(
                    "Chip Package Design",
                    f"RθJA {snap_inputs['r_theta_ja']:.1f} °C/W",
                    f"Area {snap_inputs['eff_area_mm2']:.3f} mm² · Tj {chip_pred['physics']['tj_c']:.1f}°C",
                    ACCENT_CYAN,
                ),
                unsafe_allow_html=True,
            )
        with xk4:
            st.markdown(
                f'<div class="cg-kpi-card" style="border-top: 3px solid {risk_color(chip_pred["risk_category"])};">'
                f'<div class="cg-kpi-label">Failure Risk</div>'
                f'<div style="margin-top:0.35rem;">{risk_badge_html(chip_pred["risk_category"])}</div>'
                f'<div class="cg-kpi-sub">Method: {chip_pred["explainability_method"]}</div>'
                "</div>",
                unsafe_allow_html=True,
            )

        xc_l, xc_r = st.columns(2)
        with xc_l:
            render_local_contributors_chart(chip_pred["top_contributors"])
        with xc_r:
            render_stress_breakdown_single_chart(chip_pred["stress_breakdown"])
        _render_recommendations(chip_pred["recommendations"])

    with tab_by_design:
        design_presets = {
            "Automotive Grade-1 SoC (Nominal)": {
                "r_theta_ja": 12.5,
                "eff_area_mm2": 0.120,
                "voltage_v": 1.20,
                "current_a": 3.10,
                "ambient_temp_c": 45.0,
                "freq_ghz": 1.80,
                "workload_pct": 60.0,
                "runtime_hours": 150.0,
            },
            "Compact Die / Narrow Interconnect": {
                "r_theta_ja": 14.0,
                "eff_area_mm2": 0.085,
                "voltage_v": 1.24,
                "current_a": 3.80,
                "ambient_temp_c": 50.0,
                "freq_ghz": 1.95,
                "workload_pct": 70.0,
                "runtime_hours": 150.0,
            },
            "Constrained Thermal Package (High RθJA)": {
                "r_theta_ja": 18.5,
                "eff_area_mm2": 0.120,
                "voltage_v": 1.22,
                "current_a": 3.40,
                "ambient_temp_c": 65.0,
                "freq_ghz": 1.85,
                "workload_pct": 75.0,
                "runtime_hours": 150.0,
            },
            "Overclocked Edge AI Accelerator": {
                "r_theta_ja": 11.0,
                "eff_area_mm2": 0.145,
                "voltage_v": 1.42,
                "current_a": 5.20,
                "ambient_temp_c": 58.0,
                "freq_ghz": 2.45,
                "workload_pct": 92.0,
                "runtime_hours": 150.0,
            },
        }
        def _sync_xai_design_sliders() -> None:
            preset_vals = design_presets[st.session_state["xai_design_preset"]]
            st.session_state["xai_d_rth"] = float(preset_vals["r_theta_ja"])
            st.session_state["xai_d_area"] = float(preset_vals["eff_area_mm2"])
            st.session_state["xai_d_v"] = float(preset_vals["voltage_v"])
            st.session_state["xai_d_i"] = float(preset_vals["current_a"])
            st.session_state["xai_d_ta"] = float(preset_vals["ambient_temp_c"])
            st.session_state["xai_d_f"] = float(preset_vals["freq_ghz"])
            st.session_state["xai_d_w"] = float(preset_vals["workload_pct"])
            st.session_state["xai_d_rt"] = float(preset_vals["runtime_hours"])

        chosen_design = st.selectbox(
            "Select Chip Design Profile",
            list(design_presets.keys()),
            key="xai_design_preset",
            on_change=_sync_xai_design_sliders,
        )
        dp = design_presets[chosen_design]
        d_col1, d_col2, d_col3, d_col4 = st.columns(4)
        d_rth = d_col1.slider("RθJA (°C/W)", 8.0, 20.0, float(dp["r_theta_ja"]), 0.25, key="xai_d_rth")
        d_area = d_col2.slider("Eff Area (mm²)", 0.08, 0.18, float(dp["eff_area_mm2"]), 0.005, key="xai_d_area")
        d_v = d_col3.slider("Voltage (V)", 0.85, 1.65, float(dp["voltage_v"]), 0.01, key="xai_d_v")
        d_i = d_col4.slider("Current (A)", 1.0, 7.5, float(dp["current_a"]), 0.05, key="xai_d_i")

        d_col5, d_col6, d_col7, d_col8 = st.columns(4)
        d_ta = d_col5.slider("Ambient Temp (°C)", 15.0, 95.0, float(dp["ambient_temp_c"]), 1.0, key="xai_d_ta")
        d_f = d_col6.slider("Freq (GHz)", 0.6, 3.0, float(dp["freq_ghz"]), 0.05, key="xai_d_f")
        d_w = d_col7.slider("Workload (%)", 10.0, 100.0, float(dp["workload_pct"]), 1.0, key="xai_d_w")
        d_rt = d_col8.slider("Runtime (h)", 0.0, 500.0, float(dp["runtime_hours"]), 5.0, key="xai_d_rt")

        design_inputs = {
            "voltage_v": d_v,
            "current_a": d_i,
            "ambient_temp_c": d_ta,
            "freq_ghz": d_f,
            "workload_pct": d_w,
            "runtime_hours": d_rt,
            "r_theta_ja": d_rth,
            "eff_area_mm2": d_area,
        }
        design_pred = cached_predict_sample(
            inputs_items=tuple(sorted(design_inputs.items())),
            cumulative_damage_override=None,
            top_k_explanations=6,
        )

        dk1, dk2, dk3, dk4 = st.columns(4)
        with dk1:
            st.markdown(
                kpi_card_html(
                    "Design Health Score",
                    f"{design_pred['health_score']:.1f}%",
                    f"Risk: {design_pred['risk_category']}",
                    risk_color(design_pred["risk_category"]),
                ),
                unsafe_allow_html=True,
            )
        with dk2:
            dri = design_pred["rul_interval"]
            st.markdown(
                kpi_card_html(
                    "Predicted RUL (90% CI)",
                    f"{design_pred['rul_hours']:.0f} h",
                    f"[{dri['lower_hours']:.0f}, {dri['upper_hours']:.0f}] h",
                    ACCENT_BLUE,
                ),
                unsafe_allow_html=True,
            )
        with dk3:
            st.markdown(
                kpi_card_html(
                    "Junction Temp Tj",
                    f"{design_pred['physics']['tj_c']:.1f} °C",
                    f"Power: {design_pred['physics']['power_w']:.2f} W",
                    ACCENT_CYAN,
                ),
                unsafe_allow_html=True,
            )
        with dk4:
            st.markdown(
                kpi_card_html(
                    "Current Density J",
                    f"{design_pred['physics']['current_density_a_mm2']:.1f} A/mm²",
                    f"EM Stress: {design_pred['physics']['em_stress_index']:.2f}×",
                    RISK_COLORS["Warning"],
                ),
                unsafe_allow_html=True,
            )

        dc_l, dc_r = st.columns(2)
        with dc_l:
            render_local_contributors_chart(design_pred["top_contributors"])
        with dc_r:
            render_stress_breakdown_single_chart(design_pred["stress_breakdown"])
        _render_recommendations(design_pred["recommendations"])

    st.divider()
    split_info = metrics.get("split", {})
    n_test_chips = len(split_info.get("test_chips", []))
    n_test_rows = split_info.get("test_rows", 0)
    n_cal_rows = split_info.get("calibration_rows", 0)
    n_train_rows = split_info.get("train_rows", 0)

    st.subheader("Unseen Test-Set Model Evaluation")
    st.caption(
        f"Chip-disjoint split: {len(split_info.get('train_chips', []))} train chips ({n_train_rows:,} rows) · "
        f"{len(split_info.get('calibration_chips', []))} conformal calibration chips ({n_cal_rows:,} rows) · "
        f"{n_test_chips} unseen test chips ({n_test_rows:,} rows)."
    )

    hs = metrics["health_score"]
    rul = metrics["rul_hours"]
    conf = rul["conformal"]
    rc = metrics["risk_classification"]

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(
            kpi_card_html(
                "Health Score (Test)",
                f"R² {hs['r2']:.4f}",
                f"MAE: {hs['mae']:.2f}% · RMSE: {hs['rmse']:.2f}%",
                RISK_COLORS["Healthy"],
            ),
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            kpi_card_html(
                "RUL Prediction (Test)",
                f"R² {rul['r2']:.4f}",
                f"MAE: {rul['mae']:.1f} h · RMSE: {rul['rmse']:.1f} h",
                ACCENT_CYAN,
            ),
            unsafe_allow_html=True,
        )
    with m3:
        cov_pct = conf["empirical_coverage"] * 100.0
        tgt_pct = conf["target_coverage"] * 100.0
        cov_color = RISK_COLORS["Healthy"] if cov_pct >= tgt_pct else RISK_COLORS["Warning"]
        st.markdown(
            kpi_card_html(
                "Conformal RUL Coverage",
                f"{cov_pct:.1f}%",
                f"Target: {tgt_pct:.0f}% · Mean width: {conf['mean_interval_width']:.1f} h",
                cov_color,
            ),
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            kpi_card_html(
                "Risk Accuracy / Macro F1",
                f"{rc['accuracy'] * 100:.1f}%",
                f"Macro F1: {rc['f1_macro'] * 100:.1f}%",
                ACCENT_BLUE,
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

    eval_left, eval_right = st.columns([1.15, 1.0])
    with eval_left:
        render_confusion_matrix_heatmap(rc["confusion_matrix"], rc["labels"])
    with eval_right:
        st.markdown("#### Detailed Test Metrics Summary")
        summary_rows = [
            {"Metric Group": "Health Score", "Metric": "MAE", "Value": f"{hs['mae']:.3f} %"},
            {"Metric Group": "Health Score", "Metric": "RMSE", "Value": f"{hs['rmse']:.3f} %"},
            {"Metric Group": "Health Score", "Metric": "R²", "Value": f"{hs['r2']:.4f}"},
            {"Metric Group": "RUL Hours", "Metric": "MAE", "Value": f"{rul['mae']:.2f} h"},
            {"Metric Group": "RUL Hours", "Metric": "RMSE", "Value": f"{rul['rmse']:.2f} h"},
            {"Metric Group": "RUL Hours", "Metric": "R²", "Value": f"{rul['r2']:.4f}"},
            {
                "Metric Group": "Conformal RUL",
                "Metric": "Empirical vs Target Coverage",
                "Value": f"{conf['empirical_coverage'] * 100:.2f}% vs {conf['target_coverage'] * 100:.0f}%",
            },
            {
                "Metric Group": "Conformal RUL",
                "Metric": "Mean / Median Width",
                "Value": f"{conf['mean_interval_width']:.1f} h / {conf['median_interval_width']:.1f} h",
            },
            {"Metric Group": "Risk Classifier", "Metric": "Accuracy", "Value": f"{rc['accuracy'] * 100:.2f}%"},
            {"Metric Group": "Risk Classifier", "Metric": "Macro Precision", "Value": f"{rc['precision_macro'] * 100:.2f}%"},
            {"Metric Group": "Risk Classifier", "Metric": "Macro Recall", "Value": f"{rc['recall_macro'] * 100:.2f}%"},
            {"Metric Group": "Risk Classifier", "Metric": "Macro F1", "Value": f"{rc['f1_macro'] * 100:.2f}%"},
            {
                "Metric Group": "Risk Classifier",
                "Metric": "False Alarm Rate (Any Alert)",
                "Value": f"{rc['false_alarm_rate_any_alert'] * 100:.2f}%",
            },
            {
                "Metric Group": "Risk Classifier",
                "Metric": "False Alarm Rate (Critical)",
                "Value": f"{rc['false_alarm_rate_critical'] * 100:.2f}%",
            },
        ]
        st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True, height=390)

    lstm_bench = cached_lstm_benchmark()
    if lstm_bench is not None:
        st.divider()
        st.subheader("Model Benchmark: Random Forest vs. LSTM (Same 20 Unseen Test Chips)")
        rf_b = lstm_bench["random_forest"]
        ls_b = lstm_bench["lstm"]
        engine_label = "PyTorch LSTM" if ls_b.get("engine") == "pytorch_lstm" else "LSTM (NumPy BPTT)"
        bench_df = pd.DataFrame(
            [
                {
                    "Model": "Random Forest (Main)",
                    "Uses cumulative_damage": "Yes",
                    "Features": rf_b["num_features"],
                    "Health R²": f"{rf_b['health_score']['r2']:.4f}",
                    "Health MAE": f"{rf_b['health_score']['mae']:.2f}",
                    "RUL R²": f"{rf_b['rul_hours']['r2']:.4f}",
                    "RUL MAE (h)": f"{rf_b['rul_hours']['mae']:.1f}",
                    "Conformal Cov (90% target)": f"{rf_b['rul_hours']['conformal']['empirical_coverage'] * 100:.1f}%",
                    "Model Size (MB)": f"{rf_b['model_size_mb']:.2f}",
                },
                {
                    "Model": f"{engine_label} ({ls_b['seq_len_hours']}h window)",
                    "Uses cumulative_damage": "No (sequence only)",
                    "Features": ls_b["num_features"],
                    "Health R²": f"{ls_b['health_score']['r2']:.4f}",
                    "Health MAE": f"{ls_b['health_score']['mae']:.2f}",
                    "RUL R²": f"{ls_b['rul_hours']['r2']:.4f}",
                    "RUL MAE (h)": f"{ls_b['rul_hours']['mae']:.1f}",
                    "Conformal Cov (90% target)": f"{ls_b['rul_hours']['conformal']['empirical_coverage'] * 100:.1f}%",
                    "Model Size (MB)": f"{ls_b['model_size_mb']:.3f}",
                },
            ]
        )
        st.dataframe(bench_df, width="stretch", hide_index=True)
        st.caption(
            f"LSTM trained purely from {ls_b['seq_len_hours']}-hour telemetry/physics windows "
            f"(no cumulative_damage, no runtime_hours) in {ls_b['train_time_sec']:.1f}s. "
            "Random Forest powers the live single-row What-if Simulator."
        )


# ---------------------------------------------------------------------------
# Page 4: What-if Simulator
# ---------------------------------------------------------------------------
def _apply_simulator_preset(preset_values: dict[str, float]) -> None:
    """Update Modified slider session-state keys from a preset dictionary."""
    for key, val in preset_values.items():
        st.session_state[f"mod_{key}"] = float(val)


def render_what_if_page() -> None:
    """Render interactive Baseline vs. Modified What-if reliability simulator."""
    ranges = cached_input_ranges()

    preset_col1, preset_col2, preset_col3, _ = st.columns([1, 1, 1, 2])
    with preset_col1:
        if st.button("Reset Modified to Nominal"):
            _apply_simulator_preset({k: float(ranges[k]["default"]) for k in SIMULATOR_PARAM_KEYS})
    with preset_col2:
        if st.button("Preset: High-Stress Workload"):
            _apply_simulator_preset(
                {
                    "voltage_v": 1.45,
                    "current_a": 5.4,
                    "ambient_temp_c": 78.0,
                    "freq_ghz": 2.45,
                    "workload_pct": 92.0,
                    "runtime_hours": float(ranges["runtime_hours"]["default"]),
                }
            )
    with preset_col3:
        if st.button("Preset: Thermal Derating"):
            _apply_simulator_preset(
                {
                    "voltage_v": 1.08,
                    "current_a": 2.5,
                    "ambient_temp_c": 35.0,
                    "freq_ghz": 1.4,
                    "workload_pct": 45.0,
                    "runtime_hours": float(ranges["runtime_hours"]["default"]),
                }
            )

    with st.expander("Baseline Operating Point (Defaults from API Nominal Specs)", expanded=False):
        b_col1, b_col2 = st.columns(2)
        with b_col1:
            base_left = _build_sliders_from_ranges(ranges, SIMULATOR_PARAM_KEYS[:3], "base")
        with b_col2:
            base_right = _build_sliders_from_ranges(ranges, SIMULATOR_PARAM_KEYS[3:], "base")
        baseline_inputs = {**base_left, **base_right}

    st.subheader("Modified Operating Conditions")
    m_col1, m_col2 = st.columns(2)
    with m_col1:
        mod_left = _build_sliders_from_ranges(ranges, SIMULATOR_PARAM_KEYS[:3], "mod")
    with m_col2:
        mod_right = _build_sliders_from_ranges(ranges, SIMULATOR_PARAM_KEYS[3:], "mod")
    modified_inputs = {**mod_left, **mod_right}

    result = run_what_if(baseline_inputs, modified_inputs)
    base_out = result["baseline"]
    mod_out = result["modified"]
    deltas = result["deltas"]

    if deltas["risk_changed"]:
        st.markdown(
            f'<div class="cg-alert-banner">Risk Category Transition Detected: '
            f'{base_out["risk_category"]} &rarr; {mod_out["risk_category"]}</div>',
            unsafe_allow_html=True,
        )

    st.subheader("Baseline vs. Modified Reliability Impact")
    side_base, side_mod = st.columns(2)

    with side_base:
        st.markdown(
            f"#### Baseline {risk_badge_html(base_out['risk_category'])}",
            unsafe_allow_html=True,
        )
        b1, b2, b3 = st.columns(3)
        b1.metric("Health Score", f"{base_out['health_score']:.1f}%")
        b2.metric(
            "Predicted RUL",
            f"{base_out['rul_hours']:.1f} h",
            help=f"90% CI: {base_out['rul_interval']['lower_hours']:.1f}–{base_out['rul_interval']['upper_hours']:.1f} h",
        )
        b3.metric("Power (P)", f"{base_out['physics']['power_w']:.2f} W")

        b4, b5, b6 = st.columns(3)
        b4.metric("Junction Temp (Tj)", f"{base_out['physics']['tj_c']:.1f} °C")
        b5.metric("EM Stress Index", f"{base_out['physics']['em_stress_index']:.2f}×")
        b6.metric(
            "90% Conformal RUL",
            f"{base_out['rul_interval']['lower_hours']:.0f}–{base_out['rul_interval']['upper_hours']:.0f} h",
        )

    with side_mod:
        transition_tag = "Risk Changed" if deltas["risk_changed"] else "Same Risk Tier"
        st.markdown(
            f"#### Modified {risk_badge_html(mod_out['risk_category'], transition_tag)}",
            unsafe_allow_html=True,
        )
        m1, m2, m3 = st.columns(3)
        m1.metric(
            "Health Score",
            f"{mod_out['health_score']:.1f}%",
            delta=f"{deltas['health_score_delta']:+.2f}%",
        )
        m2.metric(
            "Predicted RUL",
            f"{mod_out['rul_hours']:.1f} h",
            delta=f"{deltas['rul_hours_delta']:+.1f} h",
        )
        m3.metric(
            "Power (P)",
            f"{mod_out['physics']['power_w']:.2f} W",
            delta=f"{deltas['power_w_delta']:+.3f} W",
            delta_color="inverse",
        )

        m4, m5, m6 = st.columns(3)
        m4.metric(
            "Junction Temp (Tj)",
            f"{mod_out['physics']['tj_c']:.1f} °C",
            delta=f"{deltas['tj_c_delta']:+.2f} °C",
            delta_color="inverse",
        )
        m5.metric(
            "EM Stress Index",
            f"{mod_out['physics']['em_stress_index']:.2f}×",
            delta=f"{deltas['em_stress_delta']:+.4f}×",
            delta_color="inverse",
        )
        m6.metric(
            "90% Conformal RUL",
            f"{mod_out['rul_interval']['lower_hours']:.0f}–{mod_out['rul_interval']['upper_hours']:.0f} h",
        )

    render_what_if_mermaid(
        base_risk=base_out["risk_category"],
        mod_risk=mod_out["risk_category"],
        deltas=deltas,
    )

    render_stress_breakdown_comparison_chart(
        base_out["stress_breakdown"],
        mod_out["stress_breakdown"],
    )

    st.subheader("Smart Recommendations (Modified Scenario)")
    _render_recommendations(mod_out["recommendations"])
    _render_disclaimer(result["disclaimer"])

    if mod_out["risk_category"] in ("Warning", "Critical") or mod_out["physics"]["tj_c"] >= 90.0:
        with st.expander("Auto-Find Solution & Correct This Stress State", expanded=True):
            fix = run_find_optimal_correction(
                modified_inputs,
                current_health=mod_out["health_score"],
            )
            f1, f2, f3, f4 = st.columns(4)
            f1.metric("Corrected Tj", f"{fix['after']['tj_c']:.1f} °C", f"{-fix['impact']['tj_c_drop']:+.1f} °C")
            f2.metric("Corrected Power", f"{fix['after']['power_w']:.2f} W", f"{-fix['impact']['power_w_drop']:+.2f} W")
            f3.metric("Damage Rate Cut", f"{fix['impact']['damage_reduction_pct']:.1f}%", f"{fix['impact']['life_extension_factor']:.1f}× life")
            f4.metric("Projected RUL", f"{fix['after']['projected_rul_hours']:.0f} h", f"+{fix['impact']['projected_rul_gain_hours']:.0f} h")
            st.markdown("**Root Causes Detected:** " + " | ".join(fix["root_causes"]))
            st.markdown("**Auto-Correction Actions:**")
            for act in fix["actions_taken"]:
                st.write(f"- {act}")


# ---------------------------------------------------------------------------
# Page 5: Auto-Remediation & Self-Healing
# ---------------------------------------------------------------------------
def render_auto_remediation_page() -> None:
    """Render closed-loop failure detection, DVFS/cooling optimization, and audit log."""
    fleet_df = cached_fleet_overview()
    chip_ids = cached_chip_ids()

    st.caption(
        "Automatically detects Warning / Critical chips, diagnoses physical stress root causes, "
        "computes optimal DVFS / workload / cooling corrections, updates chip states, and logs remediations."
    )

    tab_fleet, tab_chip, tab_audit = st.tabs(
        ["Fleet Auto-Heal", "Single-Chip Inspector", "Remediation Audit Log"]
    )

    with tab_fleet:
        at_risk = fleet_df[fleet_df["pred_risk_category"].isin(["Warning", "Critical"])]
        fc1, fc2, fc3 = st.columns(3)
        with fc1:
            st.markdown(
                kpi_card_html("At-Risk Chips Detected", f"{len(at_risk)} / {len(fleet_df)}", "Warning + Critical", ACCENT_CYAN),
                unsafe_allow_html=True,
            )
        with fc2:
            st.markdown(
                kpi_card_html(
                    "Warning (DVFS Recoverable)",
                    f"{int((at_risk['pred_risk_category'] == 'Warning').sum())}",
                    "Optimize voltage / freq / cooling",
                    RISK_COLORS["Warning"],
                ),
                unsafe_allow_html=True,
            )
        with fc3:
            st.markdown(
                kpi_card_html(
                    "Critical (High Stress / EOL)",
                    f"{int((at_risk['pred_risk_category'] == 'Critical').sum())}",
                    "Immediate failover / inspection",
                    RISK_COLORS["Critical"],
                ),
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
        if st.button("Detect & Auto-Correct At-Risk Fleet", icon=":material/rocket_launch:"):
            with st.spinner("Scanning fleet, optimizing operating points, and persisting corrections..."):
                summary = run_auto_remediate_fleet(auto_apply=True)
            st.session_state["last_fleet_remediation"] = summary

        summary = st.session_state.get("last_fleet_remediation")
        if summary is not None:
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Chips Scanned", summary["total_chips_scanned"])
            r2.metric("Auto-Corrected (DVFS/Cooling)", summary["auto_corrected_count"])
            r3.metric("Failover / Replace Needed", summary["failover_required_count"])
            r4.metric("Avg Damage Rate Cut", f"{summary['avg_damage_reduction_pct']:.1f}%")

            rows = [
                {
                    "Chip ID": r["chip_id"],
                    "Regime": r["regime"],
                    "Detected Risk": r["detected_risk_category"],
                    "Health (%)": r["detected_health_score"],
                    "Outcome": r["status"],
                    "Tj Before → After (°C)": f"{r['before']['tj_c']:.1f} → {r['after']['tj_c']:.1f}",
                    "Damage Cut (%)": r["impact"]["damage_reduction_pct"],
                    "RUL Gain (h)": f"+{r['impact']['projected_rul_gain_hours']:.0f}",
                    "Primary Action": r["actions_taken"][0],
                }
                for r in summary["results"]
            ]
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    with tab_chip:
        sel_chip = st.selectbox("Select Chip to Inspect & Remediate", chip_ids, key="rem_chip")
        hist = cached_chip_history(sel_chip)
        max_idx = len(hist) - 1
        default_idx = min(max_idx, max(0, int(max_idx * 0.65)))
        hour_idx = st.slider(
            "Inspect Operating Hour Index",
            min_value=0,
            max_value=max_idx,
            value=default_idx,
            key="rem_hour_idx",
        )
        snap = hist.iloc[hour_idx]
        st.caption(
            f"Runtime: **{snap['runtime_hours']:.0f} h** | Regime: **{snap['regime']}** | "
            f"Predicted Health: **{snap['pred_health_score']:.1f}%** ({snap['pred_risk_category']})"
        )

        if st.button("Auto-Diagnose & Apply Correction for This Chip", key="rem_single_btn", icon=":material/build:"):
            single_res = run_auto_remediate_chip(
                chip_id=sel_chip,
                auto_apply=True,
                hour_index=hour_idx,
            )
            st.session_state["last_single_remediation"] = single_res

        single_res = st.session_state.get("last_single_remediation")
        if single_res is not None and single_res["chip_id"] == sel_chip:
            st.markdown(f"**Outcome:** `{single_res['status']}` | **Storage:** `{single_res['storage_mode']}`")
            sc1, sc2, sc3, sc4 = st.columns(4)
            sc1.metric(
                "Junction Temp Tj",
                f"{single_res['after']['tj_c']:.1f} °C",
                f"{-single_res['impact']['tj_c_drop']:+.1f} °C",
            )
            sc2.metric(
                "Electrical Power",
                f"{single_res['after']['power_w']:.2f} W",
                f"{-single_res['impact']['power_w_drop']:+.2f} W",
            )
            sc3.metric(
                "Damage Rate Reduction",
                f"{single_res['impact']['damage_reduction_pct']:.1f}%",
                f"{single_res['impact']['life_extension_factor']:.1f}× life",
            )
            sc4.metric(
                "Projected RUL",
                f"{single_res['after']['projected_rul_hours']:.0f} h",
                f"+{single_res['impact']['projected_rul_gain_hours']:.0f} h",
            )
            st.markdown("**Root Causes Diagnosed:**")
            for cause in single_res["root_causes"]:
                st.write(f"- {cause}")
            st.markdown("**Applied Corrections:**")
            for act in single_res["actions_taken"]:
                st.write(f"- {act}")

    with tab_audit:
        logs = fetch_remediation_history(limit=50)
        if not logs:
            st.info("No remediations logged yet. Run Fleet Auto-Heal or Single-Chip Inspector to generate audit entries.")
        else:
            log_df = pd.DataFrame(
                [
                    {
                        "ID": item.get("id", ""),
                        "Chip": item.get("chip_id", ""),
                        "Risk": item.get("detected_risk", ""),
                        "Health (%)": item.get("detected_health_score", ""),
                        "Outcome": item.get("remediation_status", ""),
                        "Damage Cut (%)": item.get("damage_reduction_pct", ""),
                        "RUL Gain (h)": item.get("projected_rul_gain_hours", ""),
                        "Timestamp": item.get("created_at", ""),
                    }
                    for item in logs
                ]
            )
            st.dataframe(log_df, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Page 6: Upload & Analyze Chip File
# ---------------------------------------------------------------------------
def render_upload_analysis_page() -> None:
    """Render custom CSV/JSON chip telemetry upload, scoring, and remediation."""
    thresholds = cached_risk_thresholds()

    st.caption(
        "Upload your own chip telemetry logs to clean glitches, compute physics stress indicators, "
        "predict Health, RUL (+90% conformal interval), Risk, and trigger Auto-Remediation."
    )

    with st.expander("Accepted File Formats & Column Schema", expanded=False):
        st.markdown(
            """
            - **Formats:** `.csv` or `.json` (array of objects, JSON lines, or `{"telemetry": [...]}`)
            - **Required 7 Columns** *(aliases like `voltage`, `current`, `temp`, `freq`, `workload`, `runtime`, `id` are auto-mapped)*:
              - `chip_id` (string, e.g. `MY-CHIP-01`)
              - `runtime_hours` (numeric, e.g. `0, 1, 2, ...`)
              - `voltage_v` (Volts, e.g. `1.20`)
              - `current_a` (Amps, e.g. `3.10`)
              - `ambient_temp_c` (°C, e.g. `45.0`)
              - `freq_ghz` (GHz, e.g. `1.80`)
              - `workload_pct` (`0–100%`, e.g. `60.0`)
            - **Optional Columns** *(auto-filled if omitted)*: `regime` (`Custom`), `r_theta_ja` (`12.5`), `eff_area_mm2` (`0.12`).
            """
        )

    col_up, col_dl = st.columns([2.2, 1.0])
    with col_up:
        uploaded = st.file_uploader(
            "Choose a chip telemetry CSV or JSON file",
            type=["csv", "json"],
        )
    with col_dl:
        st.markdown("##### Need a template?")
        sample_csv = cached_sample_upload_csv_bytes()
        st.download_button(
            label="Download Sample CSV",
            data=sample_csv,
            file_name="sample_upload_chip.csv",
            mime="text/csv",
            icon=":material/download:",
        )
        try_sample = st.button("Try Sample File Now", icon=":material/bolt:")

    if uploaded is not None:
        try:
            res = run_ingest_chip_file(uploaded.getvalue(), uploaded.name, persist=True)
            st.session_state["uploaded_analysis"] = res
        except Exception as exc:
            st.error(f"Could not process '{uploaded.name}': {exc}")
    elif try_sample:
        res = run_ingest_chip_file(
            sample_csv,
            "sample_upload_chip.csv",
            persist=True,
        )
        st.session_state["uploaded_analysis"] = res

    up_res = st.session_state.get("uploaded_analysis")
    if up_res is not None:
        prep = up_res["preprocessing_report"]
        scored = up_res["scored_df"]
        st.success(
            f"Analyzed **{up_res['filename']}** — {prep['rows_out']} rows across "
            f"{prep['num_chips']} chip(s) | Invalid glitches fixed: {prep['total_invalid_replaced']} | "
            f"Missing imputed: {prep['total_missing_imputed']} | Saved to `{up_res['storage_mode']}`"
        )

        sel_up_chip = st.selectbox("Select Uploaded Chip", up_res["chip_ids"], key="up_chip_sel")
        chip_df = scored[scored["chip_id"] == sel_up_chip].sort_values("runtime_hours").reset_index(drop=True)
        latest = chip_df.iloc[-1]
        pred_risk = str(latest["pred_risk_category"])

        u1, u2, u3, u4 = st.columns(4)
        with u1:
            st.markdown(
                kpi_card_html("Predicted Health", f"{latest['pred_health_score']:.1f}%", f"Chip: {sel_up_chip}", risk_color(pred_risk)),
                unsafe_allow_html=True,
            )
        with u2:
            st.markdown(
                kpi_card_html(
                    "Predicted RUL (90% CI)",
                    f"{latest['pred_rul_hours']:.0f} h",
                    f"[{latest['pred_rul_lower']:.0f}, {latest['pred_rul_upper']:.0f}] h",
                    ACCENT_BLUE,
                ),
                unsafe_allow_html=True,
            )
        with u3:
            st.markdown(
                kpi_card_html(
                    "Junction Temp Tj",
                    f"{latest['tj_c']:.1f} °C",
                    f"Power: {latest['power_w']:.2f} W",
                    ACCENT_CYAN,
                ),
                unsafe_allow_html=True,
            )
        with u4:
            st.markdown(
                f'<div class="cg-kpi-card" style="border-top: 3px solid {risk_color(pred_risk)};">'
                f'<div class="cg-kpi-label">Predicted Risk</div>'
                f'<div style="margin-top:0.35rem;">{risk_badge_html(pred_risk)}</div>'
                f'<div class="cg-kpi-sub">Runtime: {latest["runtime_hours"]:.0f} h</div>'
                "</div>",
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
        c_left, c_right = st.columns(2)
        with c_left:
            render_health_trajectory_chart(chip_df, thresholds, show_ground_truth=False)
        with c_right:
            render_rul_conformal_chart(chip_df, show_ground_truth=False)

        up_inputs = {
            "voltage_v": float(latest["voltage_v"]),
            "current_a": float(latest["current_a"]),
            "ambient_temp_c": float(latest["ambient_temp_c"]),
            "freq_ghz": float(latest["freq_ghz"]),
            "workload_pct": float(latest["workload_pct"]),
            "runtime_hours": float(latest["runtime_hours"]),
            "r_theta_ja": float(latest["r_theta_ja"]),
            "eff_area_mm2": float(latest["eff_area_mm2"]),
        }
        up_cum = float(latest["cumulative_damage"]) if "cumulative_damage" in chip_df.columns else None
        up_pred = cached_predict_sample(
            inputs_items=tuple(sorted(up_inputs.items())),
            cumulative_damage_override=up_cum,
            top_k_explanations=6,
        )
        st.subheader(f"AI Explanation — {sel_up_chip}")
        ux1, ux2 = st.columns(2)
        with ux1:
            render_local_contributors_chart(up_pred["top_contributors"])
        with ux2:
            render_stress_breakdown_single_chart(up_pred["stress_breakdown"])
        _render_recommendations(up_pred["recommendations"])

        if st.button("Auto-Diagnose & Correct This Uploaded Chip", key="up_rem_btn", icon=":material/build:"):
            up_rem = run_remediate_uploaded_chip_row(latest.to_dict(), auto_apply=True)
            st.session_state["uploaded_remediation"] = up_rem

        up_rem = st.session_state.get("uploaded_remediation")
        if up_rem is not None and up_rem["chip_id"] == sel_up_chip:
            st.markdown(f"**Remediation Outcome:** `{up_rem['status']}`")
            rc1, rc2, rc3 = st.columns(3)
            rc1.metric("Tj After Correction", f"{up_rem['after']['tj_c']:.1f} °C", f"{-up_rem['impact']['tj_c_drop']:+.1f} °C")
            rc2.metric("Damage Rate Cut", f"{up_rem['impact']['damage_reduction_pct']:.1f}%", f"{up_rem['impact']['life_extension_factor']:.1f}× life")
            rc3.metric("Projected RUL", f"{up_rem['after']['projected_rul_hours']:.0f} h", f"+{up_rem['impact']['projected_rul_gain_hours']:.0f} h")
            for act in up_rem["actions_taken"]:
                st.write(f"- {act}")
