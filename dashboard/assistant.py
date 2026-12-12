"""Context-aware AI Assistant and printable review generator for ChipGuard AI."""

from __future__ import annotations

import html
import re
from datetime import datetime
from typing import Any

import pandas as pd

from dashboard.data_access import (
    cached_chip_history,
    cached_chip_ids,
    cached_evaluation_metrics,
    cached_feature_importance,
    cached_fleet_overview,
    cached_input_ranges,
    cached_lstm_benchmark,
    cached_predict_sample,
    cached_risk_thresholds,
    cached_storage_mode,
    cached_stress_driver_importance,
    fetch_remediation_history,
    run_find_optimal_correction,
    run_what_if,
)


def collect_project_context(
    active_page: str,
    session_state: Any,
) -> dict[str, Any]:
    """Gather live fleet readings, model metrics, active page state, and chip telemetry."""
    fleet_df = cached_fleet_overview()
    thresholds = cached_risk_thresholds()
    metrics = cached_evaluation_metrics()
    global_imp = cached_feature_importance(top_k=5)
    stress_imp = cached_stress_driver_importance(top_k=5)
    lstm_bench = cached_lstm_benchmark()
    remediation_logs = fetch_remediation_history(limit=25)
    storage_mode = cached_storage_mode()

    risk_counts = fleet_df["pred_risk_category"].value_counts()
    healthy_cnt = int(risk_counts.get("Healthy", 0))
    warning_cnt = int(risk_counts.get("Warning", 0))
    critical_cnt = int(risk_counts.get("Critical", 0))

    sorted_fleet = fleet_df.sort_values("pred_health_score", ascending=True)
    hottest_row = fleet_df.loc[fleet_df["tj_c"].idxmax()]
    highest_em_row = fleet_df.loc[fleet_df["em_stress_index"].idxmax()]

    # Detect active chip from session state if user is inspecting one
    active_chip_id = (
        session_state.get("analysis_chip_id")
        or session_state.get("rem_chip")
        or session_state.get("assistant_focus_chip")
    )
    if active_chip_id not in set(cached_chip_ids()):
        active_chip_id = str(sorted_fleet.iloc[0]["chip_id"])

    # Detect active What-if Simulator state if user adjusted sliders
    ranges = cached_input_ranges()
    sim_keys = (
        "voltage_v",
        "current_a",
        "ambient_temp_c",
        "freq_ghz",
        "workload_pct",
        "runtime_hours",
    )
    what_if_result = None
    if any(f"mod_{k}" in session_state for k in sim_keys):
        base_inputs = {
            k: float(session_state.get(f"base_{k}", ranges[k]["default"])) for k in sim_keys
        }
        mod_inputs = {
            k: float(session_state.get(f"mod_{k}", ranges[k]["default"])) for k in sim_keys
        }
        what_if_result = run_what_if(base_inputs, mod_inputs)

    return {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "active_page": active_page,
        "storage_mode": storage_mode,
        "fleet_df": fleet_df,
        "sorted_fleet": sorted_fleet,
        "thresholds": thresholds,
        "total_chips": len(fleet_df),
        "healthy_cnt": healthy_cnt,
        "warning_cnt": warning_cnt,
        "critical_cnt": critical_cnt,
        "avg_health": float(fleet_df["pred_health_score"].mean()),
        "avg_rul": float(fleet_df["pred_rul_hours"].mean()),
        "hottest_row": hottest_row,
        "highest_em_row": highest_em_row,
        "metrics": metrics,
        "global_imp": global_imp,
        "stress_imp": stress_imp,
        "lstm_bench": lstm_bench,
        "remediation_logs": remediation_logs,
        "active_chip_id": active_chip_id,
        "what_if_result": what_if_result,
        "last_fleet_remediation": session_state.get("last_fleet_remediation"),
        "last_single_remediation": session_state.get("last_single_remediation"),
    }


def _extract_chip_id(text: str, valid_ids: set[str]) -> str | None:
    """Extract a chip ID like CHIP-042 or 'chip 42' from user text."""
    match = re.search(r"\bCHIP[-_ ]?(\d{1,3})\b", text, flags=re.IGNORECASE)
    if match:
        candidate = f"CHIP-{int(match.group(1)):03d}"
        if candidate in valid_ids:
            return candidate
    return None


def _get_chip_brief(chip_id: str) -> dict[str, Any]:
    """Load latest telemetry, predictions, XAI drivers, and optional remediation for one chip."""
    hist = cached_chip_history(chip_id)
    latest = hist.iloc[-1]
    inputs = {
        "voltage_v": float(latest["voltage_v"]),
        "current_a": float(latest["current_a"]),
        "ambient_temp_c": float(latest["ambient_temp_c"]),
        "freq_ghz": float(latest["freq_ghz"]),
        "workload_pct": float(latest["workload_pct"]),
        "runtime_hours": float(latest["runtime_hours"]),
        "r_theta_ja": float(latest["r_theta_ja"]),
        "eff_area_mm2": float(latest["eff_area_mm2"]),
    }
    cum_override = float(latest["cumulative_damage"]) if "cumulative_damage" in hist.columns else None
    pred = cached_predict_sample(
        inputs_items=tuple(sorted(inputs.items())),
        cumulative_damage_override=cum_override,
        top_k_explanations=5,
    )
    fix = None
    if str(latest["pred_risk_category"]) in ("Warning", "Critical") or float(latest["tj_c"]) >= 90.0:
        fix = run_find_optimal_correction(inputs, current_health=float(latest["pred_health_score"]))
    return {"latest": latest, "pred": pred, "fix": fix}


def generate_ai_reply(
    user_query: str,
    context: dict[str, Any],
    session_state: Any,
) -> str:
    """Understand the user's message and reply using live ChipGuard AI project data."""
    q = user_query.strip()
    q_low = q.lower()
    valid_ids = set(cached_chip_ids())

    mentioned_chip = _extract_chip_id(q, valid_ids)
    if mentioned_chip:
        session_state["assistant_focus_chip"] = mentioned_chip

    target_chip = mentioned_chip or context["active_chip_id"]
    fleet_df: pd.DataFrame = context["fleet_df"]
    sorted_fleet: pd.DataFrame = context["sorted_fleet"]
    metrics = context["metrics"]

    # 1. Explicit overall review / summary / observation request
    if any(
        kw in q_low
        for kw in (
            "overall",
            "summary",
            "review",
            "report",
            "observe",
            "status",
            "everything",
            "overview",
        )
    ) and not mentioned_chip:
        return build_executive_summary_text(context)

    # 2. Specific chip or active-chip inquiry
    if mentioned_chip or any(
        kw in q_low for kw in ("this chip", "selected chip", "current chip", "fix it", "its rul", "its health")
    ):
        brief = _get_chip_brief(target_chip)
        lat = brief["latest"]
        pred = brief["pred"]
        fix = brief["fix"]
        top_driver = pred["top_contributors"][0] if pred["top_contributors"] else None
        top_pillar = pred["stress_breakdown"][0] if pred["stress_breakdown"] else None

        lines = [
            f"**{target_chip} Diagnostics (`{lat['regime']}` regime, {float(lat['runtime_hours']):.0f} h runtime):**",
            f"- **Predicted Health:** **{float(lat['pred_health_score']):.1f}%** ({lat['pred_risk_category']}) | "
            f"**RUL:** **{float(lat['pred_rul_hours']):.1f} h** (90% CI: {float(lat['pred_rul_lower']):.1f}–{float(lat['pred_rul_upper']):.1f} h)",
            f"- **Live Telemetry:** `Tj = {float(lat['tj_c']):.1f} °C` (125°C limit), `Power = {float(lat['power_w']):.2f} W`, "
            f"`EM Stress = {float(lat['em_stress_index']):.2f}×`, `V = {float(lat['voltage_v']):.2f} V`, `I = {float(lat['current_a']):.2f} A`, "
            f"`Ta = {float(lat['ambient_temp_c']):.1f} °C`, `Freq = {float(lat['freq_ghz']):.2f} GHz`, `Workload = {float(lat['workload_pct']):.0f}%`",
        ]
        if top_pillar:
            lines.append(
                f"- **Primary Stress Pillar:** {top_pillar['factor']} (**{top_pillar['share_pct']:.1f}%** of instantaneous wear)"
            )
        if top_driver:
            lines.append(
                f"- **Top Local XAI Driver:** {top_driver['label']} (value `{top_driver['value']}`, attribution `{top_driver['contribution']:+.2f}`)"
            )
        if pred["recommendations"]:
            top_rec = pred["recommendations"][0]
            lines.append(f"- **Top Recommendation ({top_rec['priority']}):** {top_rec['action']} — *{top_rec['reason']}*")
        if fix:
            lines.append(
                f"- **Auto-Remediation Potential:** `{fix['status']}` → cuts damage rate by **{fix['impact']['damage_reduction_pct']:.1f}%** "
                f"(Tj `{fix['before']['tj_c']:.1f} → {fix['after']['tj_c']:.1f} °C`, projected RUL gain `+{fix['impact']['projected_rul_gain_hours']:.0f} h`)."
            )
        return "\n".join(lines)

    # 3. Worst / critical / warning / healthy chips & readings
    if any(
        kw in q_low
        for kw in ("critical", "warning", "healthy", "worst", "failing", "risk", "hottest", "temperature", "tj", "em stress", "readings", "fleet")
    ):
        crit_df = sorted_fleet[sorted_fleet["pred_risk_category"] == "Critical"].head(5)
        warn_df = sorted_fleet[sorted_fleet["pred_risk_category"] == "Warning"].head(5)
        hot = context["hottest_row"]
        em = context["highest_em_row"]
        lines = [
            f"**Live Fleet Telemetry Snapshot ({context['total_chips']} chips):**",
            f"- **Risk Distribution:** **{context['healthy_cnt']} Healthy** (>= {context['thresholds']['healthy_min']:.0f}%), "
            f"**{context['warning_cnt']} Warning** ({context['thresholds']['warning_min']:.0f}–{context['thresholds']['healthy_min'] - 0.1:.1f}%), "
            f"**{context['critical_cnt']} Critical** (< {context['thresholds']['warning_min']:.0f}%)",
            f"- **Fleet Averages & Extremes:** Avg Health **{context['avg_health']:.1f}%**, Avg RUL **{context['avg_rul']:.1f} h**, "
            f"Peak Tj **{float(hot['tj_c']):.1f} °C** (`{hot['chip_id']}`), Peak EM Stress **{float(em['em_stress_index']):.2f}×** (`{em['chip_id']}`)",
        ]
        if not crit_df.empty:
            crit_str = ", ".join(
                f"`{r.chip_id}` ({r.pred_health_score:.1f}%, RUL {r.pred_rul_hours:.0f}h, Tj {r.tj_c:.1f}°C)"
                for r in crit_df.itertuples()
            )
            lines.append(f"- **Lowest-Health Critical Chips:** {crit_str}")
        if not warn_df.empty:
            warn_str = ", ".join(
                f"`{r.chip_id}` ({r.pred_health_score:.1f}%, {r.regime})"
                for r in warn_df.itertuples()
            )
            lines.append(f"- **Recoverable Warning Watchlist:** {warn_str}")
        return "\n".join(lines)

    # 4. Model evaluation / accuracy / conformal / LSTM
    if any(
        kw in q_low
        for kw in ("accuracy", "metric", "evaluation", "test", "r2", "r²", "mae", "rmse", "conformal", "coverage", "lstm", "confusion", "false alarm", "model")
    ):
        hs = metrics["health_score"]
        rul = metrics["rul_hours"]
        conf = rul["conformal"]
        rc = metrics["risk_classification"]
        lines = [
            f"**Unseen Test-Set Model Performance ({len(metrics['split']['test_chips'])} held-out chips, {metrics['split']['test_rows']:,} rows):**",
            f"- **Health Score RF:** `R² = {hs['r2']:.4f}`, `MAE = {hs['mae']:.2f}%`, `RMSE = {hs['rmse']:.2f}%`",
            f"- **RUL RF + Conformal:** `R² = {rul['r2']:.4f}`, `MAE = {rul['mae']:.1f} h`, `RMSE = {rul['rmse']:.1f} h` | "
            f"**90% Conformal Coverage:** **{conf['empirical_coverage'] * 100:.2f}%** (mean interval width `{conf['mean_interval_width']:.1f} h`)",
            f"- **Risk Classifier:** Accuracy **{rc['accuracy'] * 100:.2f}%**, Macro F1 **{rc['f1_macro'] * 100:.2f}%**, "
            f"False Alarm Rate (Any Alert) **{rc['false_alarm_rate_any_alert'] * 100:.2f}%**, Critical FAR **{rc['false_alarm_rate_critical'] * 100:.2f}%**",
        ]
        if context["lstm_bench"]:
            ls = context["lstm_bench"]["lstm"]
            lines.append(
                f"- **Sequence Benchmark (LSTM, no `cumulative_damage`):** Health `R² = {ls['health_score']['r2']:.4f}`, "
                f"RUL `R² = {ls['rul_hours']['r2']:.4f}`, Conformal Coverage **{ls['rul_hours']['conformal']['empirical_coverage'] * 100:.1f}%**"
            )
        return "\n".join(lines)

    # 5. XAI / Physics / Drivers
    if any(
        kw in q_low
        for kw in ("xai", "explain", "feature", "driver", "arrhenius", "miner", "physics", "why", "cause")
    ):
        g_top = ", ".join(f"{d['label']} ({d['importance_pct']:.2f}%)" for d in context["global_imp"][:3])
        s_top = ", ".join(f"{d['label']} ({d['importance_pct']:.2f}%)" for d in context["stress_imp"][:4])
        return (
            "**Physics & Explainability Insights:**\n"
            f"- **Full Health Model Drivers:** {g_top} — dominated by Miner's rule cumulative damage tracking total wear over runtime.\n"
            f"- **Operating-Stress Drivers (excl. cumulative damage & runtime):** {s_top}.\n"
            "- **Governing Physics:** `Power = V × I`, `Tj = Ta + P × RθJA` (125°C Grade-1 limit), Arrhenius thermal aging (`Ea = 0.70 eV`), "
            "and Black's electromigration (`J² · exp(...)`)."
        )

    # 6. What-if / Auto-remediation / Recommendations
    if any(
        kw in q_low
        for kw in ("what-if", "what if", "simulat", "remediat", "heal", "dvfs", "fix", "recommend", "action", "cool")
    ):
        lines = []
        if context["what_if_result"]:
            wf = context["what_if_result"]
            d = wf["deltas"]
            lines.append(
                f"**Current What-if Simulator State:** Health `{wf['baseline']['health_score']:.1f}% → {wf['modified']['health_score']:.1f}%` "
                f"(`{d['health_score_delta']:+.2f}%`), RUL `{d['rul_hours_delta']:+.1f} h`, `Tj` `{d['tj_c_delta']:+.2f} °C`, "
                f"Risk `{wf['baseline']['risk_category']} → {wf['modified']['risk_category']}`."
            )
        if context["last_fleet_remediation"]:
            fr = context["last_fleet_remediation"]
            lines.append(
                f"**Last Fleet Auto-Heal Run:** Scanned {fr['total_chips_scanned']} chips → "
                f"**{fr['auto_corrected_count']}** auto-corrected via DVFS/cooling, "
                f"**{fr['failover_required_count']}** flagged for failover/replacement, avg damage cut **{fr['avg_damage_reduction_pct']:.1f}%**."
            )
        lines.append(
            f"**Logged Remediations:** {len(context['remediation_logs'])} audit entries in `{context['storage_mode']}` storage. "
            "Warning chips respond best to lowering voltage (`1.20 V` nominal), DVFS frequency scaling, workload caps, and airflow/cooling headroom."
        )
        return "\n".join(lines)

    # 7. Default contextual reply referencing active page & live readings
    return (
        f"I'm monitoring **{context['active_page']}** (`{context['storage_mode']}` backend). "
        f"Right now the fleet of **{context['total_chips']} chips** averages **{context['avg_health']:.1f}%** predicted health "
        f"({context['healthy_cnt']} Healthy, {context['warning_cnt']} Warning, {context['critical_cnt']} Critical; "
        f"peak Tj `{float(context['hottest_row']['tj_c']):.1f} °C` on `{context['hottest_row']['chip_id']}`).\n\n"
        "Ask me about:\n"
        "- A specific chip (e.g., *\"Diagnose CHIP-012\"* or *\"How do we fix this chip?\"*)\n"
        "- Fleet health & thermal readings (*\"Which chips are critical or hottest?\"*)\n"
        "- Model evaluation & conformal intervals (*\"How accurate is the RUL model?\"*)\n"
        "- An **overall review** (*\"Give me an overall review to print\"*)"
    )


def build_executive_summary_text(context: dict[str, Any]) -> str:
    """Build a concise, high-signal AI observation summary from live project data."""
    metrics = context["metrics"]
    hs = metrics["health_score"]
    rul = metrics["rul_hours"]
    conf = rul["conformal"]
    rc = metrics["risk_classification"]
    hot = context["hottest_row"]
    em = context["highest_em_row"]
    worst = context["sorted_fleet"].head(3)
    worst_list = ", ".join(
        f"`{r.chip_id}` ({r.pred_health_score:.1f}%, {r.regime})" for r in worst.itertuples()
    )
    top_stress = context["stress_imp"][0] if context["stress_imp"] else {"label": "EM Stress", "importance_pct": 0.0}

    return (
        f"### ChipGuard AI — Live Project Observation\n"
        f"- **Fleet Health ({context['total_chips']} Chips):** **{context['healthy_cnt']} Healthy**, "
        f"**{context['warning_cnt']} Warning**, **{context['critical_cnt']} Critical** | "
        f"Avg Health **{context['avg_health']:.1f}%** | Avg RUL **{context['avg_rul']:.1f} h**.\n"
        f"- **Highest-Risk Units:** {worst_list}.\n"
        f"- **Thermal & EM Peaks:** Max `Tj = {float(hot['tj_c']):.1f} °C` (`{hot['chip_id']}`), "
        f"Max `EM Stress = {float(em['em_stress_index']):.2f}×` (`{em['chip_id']}`).\n"
        f"- **Top Operating-Stress Driver:** {top_stress['label']} ({top_stress['importance_pct']:.2f}% of stress importance).\n"
        f"- **Model Reliability (Unseen Test Set):** Health `R² = {hs['r2']:.4f}` (`MAE {hs['mae']:.2f}%`), "
        f"RUL `R² = {rul['r2']:.4f}` (`MAE {rul['mae']:.1f} h`), "
        f"90% Conformal Coverage **{conf['empirical_coverage'] * 100:.2f}%**, "
        f"Risk Accuracy **{rc['accuracy'] * 100:.2f}%**."
    )


def build_overall_review_markdown(
    context: dict[str, Any],
    chat_messages: list[dict[str, str]],
) -> str:
    """Generate a full printable/downloadable Markdown review combining telemetry + AI findings."""
    fleet_df: pd.DataFrame = context["fleet_df"]
    sorted_fleet: pd.DataFrame = context["sorted_fleet"]
    metrics = context["metrics"]
    hs = metrics["health_score"]
    rul = metrics["rul_hours"]
    conf = rul["conformal"]
    rc = metrics["risk_classification"]
    hot = context["hottest_row"]
    em = context["highest_em_row"]

    at_risk = sorted_fleet[sorted_fleet["pred_risk_category"].isin(["Critical", "Warning"])].head(10)
    watchlist_lines = "\n".join(
        f"| {r.chip_id} | {r.regime} | {r.pred_risk_category} | {r.pred_health_score:.1f}% | "
        f"{r.pred_rul_hours:.1f} h [{r.pred_rul_lower:.0f}–{r.pred_rul_upper:.0f}] | "
        f"{r.tj_c:.1f} °C | {r.power_w:.2f} W | {r.em_stress_index:.2f}× |"
        for r in at_risk.itertuples()
    )
    if not watchlist_lines:
        watchlist_lines = "| None | - | Healthy | >=70% | - | - | - | - |"

    regime_summary = (
        fleet_df.groupby("regime")
        .agg(
            chips=("chip_id", "count"),
            avg_health=("pred_health_score", "mean"),
            avg_tj=("tj_c", "mean"),
            avg_rul=("pred_rul_hours", "mean"),
        )
        .reset_index()
    )
    regime_lines = "\n".join(
        f"| {r.regime} | {int(r.chips)} | {r.avg_health:.1f}% | {r.avg_tj:.1f} °C | {r.avg_rul:.1f} h |"
        for r in regime_summary.itertuples()
    )

    ai_notes = [m for m in chat_messages if m.get("role") == "assistant"]
    if ai_notes:
        chat_section = "\n\n".join(
            f"**AI Report #{i}:**\n{m['content']}" for i, m in enumerate(ai_notes[-6:], start=1)
        )
    else:
        chat_section = build_executive_summary_text(context)

    lstm_line = ""
    if context["lstm_bench"]:
        ls = context["lstm_bench"]["lstm"]
        lstm_line = (
            f"- **LSTM Sequence Benchmark (no `cumulative_damage`):** Health `R² = {ls['health_score']['r2']:.4f}`, "
            f"RUL `R² = {ls['rul_hours']['r2']:.4f}`, Conformal Coverage `{ls['rul_hours']['conformal']['empirical_coverage'] * 100:.1f}%`"
        )

    return f"""# ChipGuard AI — Comprehensive Reliability & AI Review Report

- **Generated:** {context['timestamp']}
- **Active View:** {context['active_page']}
- **Backend Storage:** {context['storage_mode']}

## 1. Fleet Health & Telemetry Readings
- **Total Monitored Chips:** {context['total_chips']}
- **Healthy (>= {context['thresholds']['healthy_min']:.0f}%):** {context['healthy_cnt']}
- **Warning ({context['thresholds']['warning_min']:.0f}–{context['thresholds']['healthy_min'] - 0.1:.1f}%):** {context['warning_cnt']}
- **Critical (< {context['thresholds']['warning_min']:.0f}%):** {context['critical_cnt']}
- **Fleet Mean Predicted Health:** {context['avg_health']:.1f}%
- **Fleet Mean Predicted RUL:** {context['avg_rul']:.1f} h
- **Peak Junction Temperature (Tj):** {float(hot['tj_c']):.1f} °C (`{hot['chip_id']}`, 125°C limit)
- **Peak Electromigration Stress:** {float(em['em_stress_index']):.2f}× nominal (`{em['chip_id']}`)

### Operating Regime Breakdown
| Regime | Chips | Avg Pred Health | Avg Tj | Avg Pred RUL |
|---|---:|---:|---:|---:|
{regime_lines}

## 2. Priority At-Risk Chips Watchlist (Top 10 Lowest Health)
| Chip ID | Regime | Risk | Health | RUL (90% CI) | Tj | Power | EM Stress |
|---|---|---|---:|---|---:|---:|---:|
{watchlist_lines}

## 3. Model Evaluation & Explainability (Unseen Test Chips)
- **Health Score Model:** `R² = {hs['r2']:.4f}` | `MAE = {hs['mae']:.3f}%` | `RMSE = {hs['rmse']:.3f}%`
- **RUL Model + Split Conformal:** `R² = {rul['r2']:.4f}` | `MAE = {rul['mae']:.2f} h` | **Empirical Coverage = {conf['empirical_coverage'] * 100:.2f}%** (Target 90%, Mean Width `{conf['mean_interval_width']:.1f} h`)
- **Risk Classification:** Accuracy `{rc['accuracy'] * 100:.2f}%` | Macro F1 `{rc['f1_macro'] * 100:.2f}%` | Any-Alert FAR `{rc['false_alarm_rate_any_alert'] * 100:.2f}%`
{lstm_line}

## 4. AI Assistant Reported Review & Insights
{chat_section}

## 5. Remediation Audit Summary
- **Logged Auto-Remediations:** {len(context['remediation_logs'])}

---
*Disclaimer: ChipGuard AI predictions and recommendations are software simulations based on physics-inspired telemetry models. Validate against hardware specifications prior to field actions.*
"""


def build_printable_report_html(
    context: dict[str, Any],
    chat_messages: list[dict[str, str]],
) -> str:
    """Build a standalone print-ready HTML report for browser Print / Save as PDF."""
    sorted_fleet: pd.DataFrame = context["sorted_fleet"]
    metrics = context["metrics"]
    hs = metrics["health_score"]
    rul = metrics["rul_hours"]
    conf = rul["conformal"]
    rc = metrics["risk_classification"]
    hot = context["hottest_row"]
    em = context["highest_em_row"]

    at_risk = sorted_fleet[sorted_fleet["pred_risk_category"].isin(["Critical", "Warning"])].head(10)
    rows_html = ""
    for r in at_risk.itertuples():
        badge_color = "#dc3545" if r.pred_risk_category == "Critical" else "#d97706"
        rows_html += (
            f"<tr>"
            f"<td><strong>{html.escape(str(r.chip_id))}</strong></td>"
            f"<td>{html.escape(str(r.regime))}</td>"
            f"<td style='color:{badge_color};font-weight:700;'>{html.escape(str(r.pred_risk_category))}</td>"
            f"<td>{r.pred_health_score:.1f}%</td>"
            f"<td>{r.pred_rul_hours:.1f} h ({r.pred_rul_lower:.0f}–{r.pred_rul_upper:.0f})</td>"
            f"<td>{r.tj_c:.1f} °C</td>"
            f"<td>{r.power_w:.2f} W</td>"
            f"<td>{r.em_stress_index:.2f}×</td>"
            f"</tr>"
        )
    if not rows_html:
        rows_html = "<tr><td colspan='8'>All monitored chips are currently Healthy.</td></tr>"

    ai_notes = [m for m in chat_messages if m.get("role") == "assistant"]
    if ai_notes:
        notes_html = "".join(
            f"<div class='ai-note'><div class='ai-note-title'>AI Observation #{i}</div>"
            f"<pre>{html.escape(m['content'])}</pre></div>"
            for i, m in enumerate(ai_notes[-6:], start=1)
        )
    else:
        summary_txt = build_executive_summary_text(context)
        notes_html = (
            f"<div class='ai-note'><div class='ai-note-title'>AI Observation Summary</div>"
            f"<pre>{html.escape(summary_txt)}</pre></div>"
        )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>ChipGuard AI — Overall Review Report</title>
<style>
  body {{
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    color: #1e2226;
    background: #ffffff;
    margin: 0;
    padding: 20px 24px;
    line-height: 1.5;
  }}
  .header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    border-bottom: 2px solid #6b5eae;
    padding-bottom: 12px;
    margin-bottom: 18px;
  }}
  .header h1 {{ margin: 0; font-size: 20px; color: #343a40; }}
  .meta {{ font-size: 12px; color: #6c757d; margin-top: 4px; }}
  .print-btn {{
    background: #6b5eae;
    color: #ffffff;
    border: none;
    border-radius: 6px;
    padding: 8px 14px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
  }}
  .kpis {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 10px;
    margin-bottom: 18px;
  }}
  .kpi {{
    border: 1px solid #dee2e6;
    border-radius: 6px;
    padding: 10px;
    background: #f8f9fa;
  }}
  .kpi-lbl {{ font-size: 11px; text-transform: uppercase; color: #6c757d; font-weight: 700; }}
  .kpi-val {{ font-size: 18px; font-weight: 700; color: #343a40; margin-top: 2px; }}
  h2 {{ font-size: 15px; color: #343a40; margin: 18px 0 8px 0; border-bottom: 1px dashed #ccd2d8; padding-bottom: 4px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; margin-bottom: 14px; }}
  th, td {{ border: 1px solid #dee2e6; padding: 6px 8px; text-align: left; }}
  th {{ background: #f1f4f8; color: #343a40; font-weight: 700; }}
  .ai-note {{
    background: #f7f8fa;
    border: 1px solid #e1dfef;
    border-left: 4px solid #6b5eae;
    border-radius: 6px;
    padding: 10px 12px;
    margin-bottom: 10px;
  }}
  .ai-note-title {{ font-size: 12px; font-weight: 700; color: #6b5eae; margin-bottom: 4px; }}
  pre {{ white-space: pre-wrap; font-family: inherit; margin: 0; font-size: 12.5px; color: #343a40; }}
  .footer {{ margin-top: 16px; font-size: 11px; color: #6c757d; border-top: 1px solid #dee2e6; padding-top: 8px; }}
  @media print {{
    .no-print {{ display: none !important; }}
    body {{ padding: 0; }}
  }}
</style>
</head>
<body>
  <div class="header">
    <div>
      <h1>ChipGuard AI — Overall Telemetry &amp; Diagnostic Review</h1>
      <div class="meta">Generated: {html.escape(context['timestamp'])} | View: {html.escape(context['active_page'])} | Storage: {html.escape(context['storage_mode'])}</div>
    </div>
    <button class="print-btn no-print" onclick="window.print()">Print / Save as PDF</button>
  </div>

  <div class="kpis">
    <div class="kpi"><div class="kpi-lbl">Total Chips</div><div class="kpi-val">{context['total_chips']}</div></div>
    <div class="kpi"><div class="kpi-lbl">Healthy</div><div class="kpi-val" style="color:#198754;">{context['healthy_cnt']}</div></div>
    <div class="kpi"><div class="kpi-lbl">Warning</div><div class="kpi-val" style="color:#d97706;">{context['warning_cnt']}</div></div>
    <div class="kpi"><div class="kpi-lbl">Critical</div><div class="kpi-val" style="color:#dc3545;">{context['critical_cnt']}</div></div>
    <div class="kpi"><div class="kpi-lbl">Avg Health</div><div class="kpi-val">{context['avg_health']:.1f}%</div></div>
  </div>

  <h2>Live Fleet Extremes &amp; Model Verification</h2>
  <p style="font-size:12.5px;margin:4px 0 10px 0;">
    <strong>Peak Tj:</strong> {float(hot['tj_c']):.1f} °C ({html.escape(str(hot['chip_id']))}) &nbsp;|&nbsp;
    <strong>Peak EM Stress:</strong> {float(em['em_stress_index']):.2f}× ({html.escape(str(em['chip_id']))}) &nbsp;|&nbsp;
    <strong>Health R²:</strong> {hs['r2']:.4f} (MAE {hs['mae']:.2f}%) &nbsp;|&nbsp;
    <strong>RUL R²:</strong> {rul['r2']:.4f} (MAE {rul['mae']:.1f} h) &nbsp;|&nbsp;
    <strong>90% Conformal Coverage:</strong> {conf['empirical_coverage'] * 100:.2f}% &nbsp;|&nbsp;
    <strong>Risk Accuracy:</strong> {rc['accuracy'] * 100:.2f}%
  </p>

  <h2>Priority At-Risk Watchlist (Lowest Predicted Health)</h2>
  <table>
    <thead>
      <tr><th>Chip ID</th><th>Regime</th><th>Risk</th><th>Health</th><th>RUL (90% CI)</th><th>Tj</th><th>Power</th><th>EM Stress</th></tr>
    </thead>
    <tbody>{rows_html}</tbody>
  </table>

  <h2>AI Assistant Reported Review &amp; Findings</h2>
  {notes_html}

  <div class="footer">
    ChipGuard AI — Simulated Edge/Automotive SoC reliability telemetry &amp; physics-informed ML review. Logged auto-remediations: {len(context['remediation_logs'])}.
  </div>
</body>
</html>"""
