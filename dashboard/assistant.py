"""Fast ChatGPT-style Personal Assistant and printable review generator for ChipGuard AI."""

from __future__ import annotations

import html
import os
import re
from datetime import datetime
from typing import Any, Iterator

import pandas as pd
import requests
import streamlit as st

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


def resolve_assistant_credentials(
    session_state: Any,
    st_secrets: Any = None,
) -> tuple[str, str]:
    """Silently resolve (token, engine) from session, environment, or secrets."""
    user_token = str(session_state.get("assistant_token_input", "") or "").strip()
    pref = str(session_state.get("assistant_engine_select", "Auto") or "Auto")

    env_gemini = (
        os.environ.get("GEMINI_API_KEY", "").strip()
        or os.environ.get("GOOGLE_API_KEY", "").strip()
    )
    env_openai = os.environ.get("OPENAI_API_KEY", "").strip()

    secret_gemini = ""
    secret_openai = ""
    if st_secrets is not None:
        try:
            secret_gemini = str(
                st_secrets.get("GEMINI_API_KEY", "") or st_secrets.get("GOOGLE_API_KEY", "")
            ).strip()
            secret_openai = str(st_secrets.get("OPENAI_API_KEY", "")).strip()
        except Exception:
            pass

    token = user_token
    if not token:
        if pref == "OpenAI":
            token = env_openai or secret_openai or env_gemini or secret_gemini
        else:
            token = env_gemini or secret_gemini or env_openai or secret_openai

    if not token:
        return "", "Local"

    if pref == "Gemini":
        return token, "Gemini"
    if pref == "OpenAI":
        return token, "OpenAI"
    return (token, "OpenAI") if token.startswith("sk-") else (token, "Gemini")


@st.cache_data(ttl=20, show_spinner=False)
def _cached_fleet_snapshot() -> dict[str, Any]:
    """Compute and cache fleet summary tables and extremes for instant chat responses."""
    fleet_df = cached_fleet_overview()
    thresholds = cached_risk_thresholds()
    metrics = cached_evaluation_metrics()
    global_imp = cached_feature_importance(top_k=5)
    stress_imp = cached_stress_driver_importance(top_k=5)
    lstm_bench = cached_lstm_benchmark()

    risk_counts = fleet_df["pred_risk_category"].value_counts()
    sorted_fleet = fleet_df.sort_values("pred_health_score", ascending=True)
    hottest_row = fleet_df.loc[fleet_df["tj_c"].idxmax()].to_dict()
    highest_em_row = fleet_df.loc[fleet_df["em_stress_index"].idxmax()].to_dict()

    return {
        "fleet_df": fleet_df,
        "sorted_fleet": sorted_fleet,
        "thresholds": thresholds,
        "total_chips": len(fleet_df),
        "healthy_cnt": int(risk_counts.get("Healthy", 0)),
        "warning_cnt": int(risk_counts.get("Warning", 0)),
        "critical_cnt": int(risk_counts.get("Critical", 0)),
        "avg_health": float(fleet_df["pred_health_score"].mean()),
        "avg_rul": float(fleet_df["pred_rul_hours"].mean()),
        "hottest_row": hottest_row,
        "highest_em_row": highest_em_row,
        "metrics": metrics,
        "global_imp": global_imp,
        "stress_imp": stress_imp,
        "lstm_bench": lstm_bench,
    }


def collect_project_context(
    active_page: str,
    session_state: Any,
) -> dict[str, Any]:
    """Gather cached fleet readings, model metrics, active page state, and chip telemetry."""
    snap = _cached_fleet_snapshot()
    remediation_logs = fetch_remediation_history(limit=25)
    storage_mode = cached_storage_mode()

    active_chip_id = (
        session_state.get("analysis_chip_id")
        or session_state.get("rem_chip")
        or session_state.get("assistant_focus_chip")
    )
    if active_chip_id not in set(cached_chip_ids()):
        active_chip_id = str(snap["sorted_fleet"].iloc[0]["chip_id"])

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
        **snap,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "active_page": active_page,
        "storage_mode": storage_mode,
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


@st.cache_data(show_spinner=False)
def _get_chip_brief(chip_id: str, include_fix: bool = False) -> dict[str, Any]:
    """Load cached latest telemetry, predictions, XAI drivers, and optional remediation."""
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
    if include_fix and (
        str(latest["pred_risk_category"]) in ("Warning", "Critical") or float(latest["tj_c"]) >= 90.0
    ):
        fix = run_find_optimal_correction(inputs, current_health=float(latest["pred_health_score"]))
    return {"latest": latest.to_dict(), "pred": pred, "fix": fix}


def build_llm_system_prompt(
    context: dict[str, Any],
    focus_chip_id: str | None = None,
) -> str:
    """Construct a grounded system prompt with full ChipGuard AI project info & live readings."""
    fleet_df: pd.DataFrame = context["fleet_df"]
    sorted_fleet: pd.DataFrame = context["sorted_fleet"]
    metrics = context["metrics"]
    hs = metrics["health_score"]
    rul = metrics["rul_hours"]
    conf = rul["conformal"]
    rc = metrics["risk_classification"]
    hot = context["hottest_row"]
    em = context["highest_em_row"]

    regime_tbl = (
        fleet_df.groupby("regime")
        .agg(
            chips=("chip_id", "count"),
            avg_health=("pred_health_score", "mean"),
            avg_tj=("tj_c", "mean"),
            avg_rul=("pred_rul_hours", "mean"),
        )
        .reset_index()
    )
    regime_lines = "; ".join(
        f"{r.regime}: {int(r.chips)} chips, avg health {r.avg_health:.1f}%, avg Tj {r.avg_tj:.1f}C, avg RUL {r.avg_rul:.1f}h"
        for r in regime_tbl.itertuples()
    )

    worst_lines = "\n".join(
        f"- {r.chip_id} ({r.regime}): risk={r.pred_risk_category}, health={r.pred_health_score:.1f}%, "
        f"RUL={r.pred_rul_hours:.1f}h [90% CI {r.pred_rul_lower:.0f}-{r.pred_rul_upper:.0f}h], "
        f"Tj={r.tj_c:.1f}C, P={r.power_w:.2f}W, EM={r.em_stress_index:.2f}x"
        for r in sorted_fleet.head(6).itertuples()
    )

    chip_id = focus_chip_id or context["active_chip_id"]
    brief = _get_chip_brief(chip_id, include_fix=False)
    lat = brief["latest"]
    pred = brief["pred"]
    pillars = ", ".join(f"{b['factor']}: {b['share_pct']:.1f}%" for b in pred["stress_breakdown"])
    xai = ", ".join(f"{c['label']}={c['value']} ({c['contribution']:+.2f})" for c in pred["top_contributors"][:3])

    return f"""You are ChipGuard AI Personal Assistant — knowledgeable, clear, and conversational like ChatGPT.
Answer the user's actual question directly first (whether it is conceptual, about the project architecture, or about live chip telemetry), then weave in relevant facts from ChipGuard AI. Never mention internal credentials or tokens.

ABOUT THE CHIPGUARD AI PROJECT:
- Purpose: Intelligent, Explainable Semiconductor Health & Reliability Prediction System ("Predict Before Failure. Understand Before Action. Self-Heal Before Downtime.").
- Dataset: 100 synthetic Edge/Automotive SoC chips (`CHIP-001` to `CHIP-100`, 27,752 hourly rows) across 4 regimes (Normal, High-Temp, High-Stress, Variable-Workload). Nominal specs: 1.20 V, 3.20 A, 1.80 GHz, Grade-1 Tj limit 125°C.
- Split: Strictly chip-disjoint 60 train / 20 conformal calibration / 20 unseen test chips (zero data leakage).
- Physics Engine: Power (P = V×I), Junction Temp (Tj = Ta + P×RθJA), Current Density (J = I/A), Arrhenius thermal acceleration (Ea = 0.70 eV), Black's electromigration, and Miner's cumulative damage.
- Models: Random Forest (Health Score 0–100%, RUL hours, Risk Classifier: Healthy >=70%, Warning 40–69.9%, Critical <40%) + Split Conformal 90% RUL prediction intervals + Sequence-only LSTM benchmark (no cumulative_damage).
- Dashboard Pages: (1) Overview Dashboard, (2) Individual Chip Analysis, (3) AI Explanation & Model Evaluation, (4) What-if Simulator, (5) Auto-Remediation & Self-Healing (DVFS, workload, cooling optimization + Firestore/local fallback).

LIVE TELEMETRY ({context['timestamp']}, page: {context['active_page']}):
- Fleet ({context['total_chips']} chips): {context['healthy_cnt']} Healthy, {context['warning_cnt']} Warning, {context['critical_cnt']} Critical | Avg Health={context['avg_health']:.1f}% | Avg RUL={context['avg_rul']:.1f}h
- Extremes: Peak Tj={float(hot['tj_c']):.1f}C ({hot['chip_id']}), Peak EM={float(em['em_stress_index']):.2f}x ({em['chip_id']})
- Regimes: {regime_lines}
- Lowest Health Chips:
{worst_lines}
- Focused Chip {chip_id} ({lat['regime']}): Health={float(lat['pred_health_score']):.1f}% ({lat['pred_risk_category']}), RUL={float(lat['pred_rul_hours']):.1f}h, Tj={float(lat['tj_c']):.1f}C, P={float(lat['power_w']):.2f}W, EM={float(lat['em_stress_index']):.2f}x | Stress: {pillars} | XAI: {xai}
- Test Metrics: Health R2={hs['r2']:.4f} (MAE {hs['mae']:.2f}%), RUL R2={rul['r2']:.4f} (MAE {rul['mae']:.1f}h), 90% Conformal Coverage={conf['empirical_coverage']*100:.2f}%, Risk Acc={rc['accuracy']*100:.2f}%
"""


def _call_gemini_assistant(
    token: str,
    user_query: str,
    system_prompt: str,
    session_state: Any,
) -> str:
    """Call Gemini Interactions API with fast timeout and multi-turn state."""
    from google import genai

    client = genai.Client(api_key=token, http_options={"timeout": 10})
    prev_id = session_state.get("gemini_interaction_id")
    kwargs: dict[str, Any] = {
        "model": "gemini-3.5-flash-lite",
        "input": user_query,
        "system_instruction": system_prompt,
    }
    if prev_id:
        kwargs["previous_interaction_id"] = prev_id

    interaction = client.interactions.create(**kwargs)
    if getattr(interaction, "id", None):
        session_state["gemini_interaction_id"] = interaction.id
    text = getattr(interaction, "output_text", None)
    if not text:
        raise RuntimeError("Empty response")
    return str(text).strip()


def _call_openai_assistant(
    token: str,
    user_query: str,
    system_prompt: str,
    chat_history: list[dict[str, str]],
) -> str:
    """Call OpenAI Chat Completions API with a fast 10s timeout."""
    recent = [
        {"role": m["role"], "content": m["content"]}
        for m in chat_history[-8:]
        if m.get("role") in ("user", "assistant")
    ]
    resp = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        json={
            "model": "gpt-4o-mini",
            "messages": [
                {"role": "system", "content": system_prompt},
                *recent,
                {"role": "user", "content": user_query},
            ],
            "temperature": 0.4,
        },
        timeout=10,
    )
    resp.raise_for_status()
    return str(resp.json()["choices"][0]["message"]["content"]).strip()


def _answer_conceptual_or_project_question(
    q_low: str,
    context: dict[str, Any],
) -> str | None:
    """Answer conceptual semiconductor, ML, and ChipGuard AI project questions like ChatGPT."""
    metrics = context["metrics"]
    hs = metrics["health_score"]
    rul = metrics["rul_hours"]
    conf = rul["conformal"]
    rc = metrics["risk_classification"]
    hot = context["hottest_row"]

    # "what is chip" / "what is a chip" / "what is semiconductor"
    if re.search(r"\b(what\s+is\s+(a\s+)?(chip|chips|soc|semiconductor|silicon|ic)|define\s+chip|explain\s+chip)\b", q_low) or q_low.strip("?!. ") in ("chip", "chips", "semiconductor"):
        return (
            "A **semiconductor chip** (integrated circuit or **SoC — System-on-Chip**) is a tiny piece of silicon containing millions or billions of transistors that powers compute, sensing, and control in **automotive ECUs, edge AI devices, satellites, medical equipment, and industrial controllers**.\n\n"
            "### How Chips Work in ChipGuard AI\n"
            "- **Fleet Scale:** This project monitors **100 simulated Edge/Automotive SoC chips** (`CHIP-001` through `CHIP-100`, totaling **27,752 hourly telemetry rows**) across 4 operating regimes: `Normal`, `High-Temp`, `High-Stress`, and `Variable-Workload`.\n"
            "- **Nominal Spec:** Supply voltage `1.20 V`, active current `3.20 A` (`3.84 W` nominal power), clock `1.80 GHz`, ambient `45°C`, thermal resistance `12.5 °C/W`, and an **automotive Grade-1 junction temperature limit of `125°C`**.\n"
            f"- **Live Snapshot:** Right now, **{context['healthy_cnt']}** chips are Healthy (`>=70%`), **{context['warning_cnt']}** are Warning (`40–69.9%`), and **{context['critical_cnt']}** are Critical (`<40%`), with peak `Tj = {float(hot['tj_c']):.1f} °C` on `{hot['chip_id']}`."
        )

    # "what is chipguard" / "about this project" / "explain this project" / "how does it work"
    if re.search(r"\b(chipguard|this\s+project|the\s+project|about\s+project|how\s+does\s+(it|this|chipguard)\s+work|architecture|pipeline|overview\s+of\s+project)\b", q_low):
        return (
            "**ChipGuard AI** is an *Intelligent, Explainable Semiconductor Health & Reliability Prediction System* designed to **predict failure before it happens, explain why, quantify uncertainty, and self-heal operating stress**.\n\n"
            "### End-to-End Project Architecture\n"
            "1. **Telemetry & Cleaning:** Simulates 100 Edge/Automotive SoCs with realistic noise, glitches, and missing values, then cleans and smooths them causally.\n"
            "2. **Physics-Inspired Stress Engine:** Computes electrical power (`P = V × I`), junction temperature (`Tj = Ta + P × RθJA`), current density (`J = I / A`), Arrhenius thermal acceleration, Black's electromigration stress, and Miner's cumulative damage.\n"
            "3. **Machine Learning + Conformal Uncertainty:** Trained on **60 chips**, calibrated on **20 chips**, and tested on **20 unseen chips** (zero data leakage):\n"
            f"   - **Health Score (0–100%):** `R² = {hs['r2']:.4f}` (`MAE = {hs['mae']:.2f}%`)\n"
            f"   - **Remaining Useful Life (RUL):** `R² = {rul['r2']:.4f}` (`MAE = {rul['mae']:.1f} h`) with **90% Split Conformal Intervals** (**{conf['empirical_coverage'] * 100:.1f}%** empirical coverage)\n"
            f"   - **Failure Risk Classifier:** **{rc['accuracy'] * 100:.2f}%** accuracy across `Healthy`, `Warning`, and `Critical`\n"
            "4. **3-View Explainable AI (XAI):** Global Random Forest importance, an operating-stress driver view (excluding `cumulative_damage`), and a 5-pillar physics stress breakdown.\n"
            "5. **Closed-Loop Auto-Remediation & What-if Simulator:** Optimizes DVFS voltage/frequency, workload, and cooling to cut damage rates and logs actions to Cloud Firestore or local fallback storage."
        )

    # "what is rul" / "remaining useful life"
    if re.search(r"\b(what\s+is\s+rul|remaining\s+useful\s+life|explain\s+rul)\b", q_low):
        return (
            "**Remaining Useful Life (RUL)** is the estimated number of operating hours a semiconductor chip has left before reaching its failure threshold (Miner's cumulative damage `= 1.0`).\n\n"
            f"- **In ChipGuard AI:** Our Random Forest RUL model achieves **`R² = {rul['r2']:.4f}`** (`MAE = {rul['mae']:.1f} hours`) on 20 unseen test chips, and the fleet currently averages **{context['avg_rul']:.1f} hours** remaining.\n"
            f"- **Uncertainty Bounds:** Rather than giving a single overconfident number, ChipGuard wraps every RUL prediction in a **90% Split Conformal prediction interval** (`pred_rul_lower` to `pred_rul_upper`), achieving **{conf['empirical_coverage'] * 100:.2f}%** empirical coverage with a mean width of `{conf['mean_interval_width']:.1f} h`."
        )

    # "what is conformal" / "conformal prediction" / "uncertainty"
    if re.search(r"\b(conformal|uncertainty|prediction\s+interval|confidence\s+band)\b", q_low):
        return (
            "**Split Conformal Prediction** is a distribution-free uncertainty method that guarantees calibrated prediction intervals around ML estimates.\n\n"
            f"- **How ChipGuard AI uses it:** After training the RUL model on 60 chips, we calibrate residual quantiles (`alpha = 0.10`, target **90% coverage**) on **20 separate calibration chips** (`{conf['n_calibration']:,}` rows, `q_hat = {conf['q_hat']:.2f} h`).\n"
            f"- **Test Result:** On the **20 unseen test chips**, the shaded 90% RUL band achieves **{conf['empirical_coverage'] * 100:.2f}% empirical coverage** (mean width `{conf['mean_interval_width']:.1f} h`), helping engineers plan maintenance using the conservative lower bound."
        )

    # "what is tj" / "junction temperature" / "thermal"
    if re.search(r"\b(what\s+is\s+(tj|junction\s+temp|arrhenius)|explain\s+(tj|arrhenius|thermal))\b", q_low):
        return (
            "**Junction Temperature (`Tj`)** is the internal operating temperature of the silicon die, governed by `Tj = Ta + P × RθJA` (ambient temperature plus electrical power times thermal resistance).\n\n"
            f"- **Automotive Grade-1 Limit:** **`125°C`** — exceeding this accelerates **Arrhenius thermal aging** (`Ea = 0.70 eV`) exponentially.\n"
            f"- **In ChipGuard AI:** Thermal/Arrhenius stress carries **42%** weight in the 5-pillar stress model. Right now the hottest unit in the fleet is `{hot['chip_id']}` at **`{float(hot['tj_c']):.1f} °C`**."
        )

    # "what is electromigration" / "em stress" / "black's equation"
    if re.search(r"\b(what\s+is\s+(em|electromigration|black)|explain\s+(em|electromigration|miner))\b", q_low):
        em = context["highest_em_row"]
        return (
            "**Electromigration (EM)** is the gradual physical displacement of metal atoms in chip interconnects caused by high sustained electrical current density (`J = I / A`) and high temperature—modeled by **Black's equation** (`J² · exp(...)`).\n\n"
            "- **Miner's Rule (`cumulative_damage`):** Accumulates hourly stress damage from 0 toward failure (`1.0`).\n"
            f"- **In ChipGuard AI:** Electromigration carries **28%** weight in the 5-pillar stress breakdown and is the **#1 operating-stress driver** when cumulative history is excluded. Peak EM stress in the fleet is currently **`{float(em['em_stress_index']):.2f}×`** on `{em['chip_id']}`."
        )

    # "what is dvfs" / "auto remediation" / "self healing"
    if re.search(r"\b(what\s+is\s+(dvfs|auto[- ]?remediation|self[- ]?healing)|how\s+does\s+(remediation|self[- ]?healing)\s+work)\b", q_low):
        return (
            "**DVFS (Dynamic Voltage & Frequency Scaling)** lowers supply voltage and clock frequency during thermal or electrical stress—cutting power (`P = V × I`) and dramatically slowing silicon wear.\n\n"
            "- **Closed-Loop Auto-Remediation in ChipGuard AI:**\n"
            "  1. Detects `Warning` / `Critical` chips and diagnoses physical root causes (over-temperature, high EM, over-voltage, high workload).\n"
            "  2. Searches for optimal safe DVFS, workload cap, and cooling adjustments (`find_optimal_correction`).\n"
            "  3. For recoverable chips, cuts future damage rate (`54%–99%`) and extends projected RUL. For severely degraded chips (`Health < 15%`), software cannot undo physical wear, so it honestly triggers **`failover_required`** (limp-mode + replacement)."
        )

    # "what is lstm" / "why lstm"
    if re.search(r"\b(what\s+is\s+lstm|why\s+lstm|compare.*lstm)\b", q_low):
        if context["lstm_bench"]:
            rf_b = context["lstm_bench"]["random_forest"]
            ls_b = context["lstm_bench"]["lstm"]
            return (
                "An **LSTM (Long Short-Term Memory)** network is a sequence deep-learning model that reads rolling windows of raw/physics telemetry without seeing `cumulative_damage` or `runtime_hours`.\n\n"
                f"- **Why ChipGuard AI benchmarks both:** Random Forest with cumulative features gets Health `R² = {rf_b['health_score']['r2']:.4f}` and RUL `R² = {rf_b['rul_hours']['r2']:.4f}` (and runs sub-millisecond for live What-if sliders), while the **{ls_b['seq_len_hours']}-hour sequence-only LSTM** proves temporal telemetry alone still captures degradation (`Health R² = {ls_b['health_score']['r2']:.4f}`, `RUL R² = {ls_b['rul_hours']['r2']:.4f}`)."
            )

    # "what is xai" / "shap" / "explainability"
    if re.search(r"\b(what\s+is\s+(xai|shap|explainab)|explain\s+xai)\b", q_low):
        return (
            "**Explainable AI (XAI)** reveals *why* the model predicts a chip's Health Score and Risk tier so engineers can trust and act on alerts.\n\n"
            "- **ChipGuard AI's 3-View XAI Stack:**\n"
            "  1. **Full Health Model Importance:** Shows overall drivers (led by Miner's `cumulative_damage`).\n"
            "  2. **Operating-Stress Driver Importance:** Excludes `cumulative_damage` & `runtime_hours` to highlight actionable knobs (`EM Stress`, `Tj`, `Arrhenius`).\n"
            "  3. **Local Per-Chip Contributions + 5-Pillar Stress Breakdown:** Decomposes any single chip's snapshot into Thermal (42%), EM (28%), Voltage (15%), Frequency (10%), and Workload (5%)."
        )

    return None


def _generate_local_conversational_reply(
    user_query: str,
    context: dict[str, Any],
    session_state: Any,
    mentioned_chip: str | None,
) -> str:
    """Instant (<10ms) ChatGPT-style grounded reply covering concepts, project info, and telemetry."""
    q = user_query.strip()
    q_low = q.lower()
    target_chip = mentioned_chip or context["active_chip_id"]
    fleet_df: pd.DataFrame = context["fleet_df"]
    sorted_fleet: pd.DataFrame = context["sorted_fleet"]
    metrics = context["metrics"]

    # 1. Greetings
    if re.fullmatch(r"(hi|hello|hey|hii+|hola|yo|good\s*(morning|afternoon|evening))[!.]*", q_low):
        worst = sorted_fleet.iloc[0]
        return (
            f"Hi! I'm your **ChipGuard AI** assistant, currently observing **{context['active_page']}**. "
            f"Right now **{context['critical_cnt']}** chips are Critical and **{context['warning_cnt']}** are Warning "
            f"(lowest is `{worst['chip_id']}` at **{float(worst['pred_health_score']):.1f}%** health, `{worst['regime']}`). "
            "Ask me anything about this project, semiconductor physics, or live chip readings!"
        )

    # 2. Identity / Help
    if any(p in q_low for p in ("who are you", "what can you do", "help me", "how can you help")):
        return (
            "I'm your **ChipGuard AI Personal Assistant**—I combine knowledge of the full project architecture "
            f"with live readings across all **{context['total_chips']} monitored chips**.\n\n"
            "You can ask me conceptual questions (*\"What is a chip?\"*, *\"How does Conformal RUL work?\"*), "
            "project questions (*\"Explain ChipGuard AI architecture\"*), or live diagnostics (*\"Diagnose CHIP-012\"*, *\"Which chips are hottest?\"*)."
        )

    # 3. Conceptual & Project Questions ("what is chip", "what is chipguard", "what is rul", etc.)
    conceptual = _answer_conceptual_or_project_question(q_low, context)
    if conceptual is not None:
        session_state["assistant_last_topic"] = "conceptual"
        return conceptual

    # 4. Regime comparison
    if any(p in q_low for p in ("regime", "compare", "normal vs", "high-stress", "high-temp", "variable")):
        reg = (
            fleet_df.groupby("regime")
            .agg(
                chips=("chip_id", "count"),
                health=("pred_health_score", "mean"),
                tj=("tj_c", "mean"),
                rul=("pred_rul_hours", "mean"),
                crit=("pred_risk_category", lambda s: int((s == "Critical").sum())),
            )
            .reset_index()
            .sort_values("health")
        )
        rows = "\n".join(
            f"- **{r.regime}** ({int(r.chips)} chips): Avg Health **{r.health:.1f}%**, Avg Tj **{r.tj:.1f} °C**, "
            f"Avg RUL **{r.rul:.1f} h**, Critical **{r.crit}**"
            for r in reg.itertuples()
        )
        return f"Here is how the **4 operating regimes** compare right now:\n{rows}"

    # 5. Healthiest / best chips
    if any(p in q_low for p in ("best", "healthiest", "safest", "longest rul")):
        top_good = sorted_fleet.tail(5).iloc[::-1]
        items = "\n".join(
            f"- `{r.chip_id}` ({r.regime}): **{r.pred_health_score:.1f}%** health, RUL **{r.pred_rul_hours:.1f} h**, `Tj = {r.tj_c:.1f} °C`"
            for r in top_good.itertuples()
        )
        return f"**Top 5 Healthiest Chips:**\n{items}"

    # 6. Electrical & workload readings
    if any(p in q_low for p in ("power", "watt", "voltage", "current", "freq", "clock", "workload")):
        max_p = fleet_df.loc[fleet_df["power_w"].idxmax()]
        brief = _get_chip_brief(target_chip, include_fix=False)
        lat = brief["latest"]
        return (
            f"**Electrical & Workload Readings:**\n"
            f"- **Fleet Mean Power:** **{fleet_df['power_w'].mean():.2f} W** (peak **{float(max_p['power_w']):.2f} W** on `{max_p['chip_id']}`)\n"
            f"- **Fleet Avg V / I / Freq / Workload:** **{fleet_df['voltage_v'].mean():.2f} V** · "
            f"**{fleet_df['current_a'].mean():.2f} A** · **{fleet_df['freq_ghz'].mean():.2f} GHz** · **{fleet_df['workload_pct'].mean():.0f}%**\n"
            f"- **Focused Chip (`{target_chip}`):** `V={float(lat['voltage_v']):.2f}V`, `I={float(lat['current_a']):.2f}A`, "
            f"`P={float(lat['power_w']):.2f}W`, `Freq={float(lat['freq_ghz']):.2f}GHz`"
        )

    # 7. Overall review / summary / status
    if any(kw in q_low for kw in ("overall", "summary", "review", "report", "observe", "status", "everything", "overview")):
        return build_executive_summary_text(context)

    # 8. Specific chip diagnostics or follow-ups
    if mentioned_chip or any(
        kw in q_low for kw in ("this chip", "selected chip", "current chip", "fix it", "its rul", "its health", "why", "what should", "diagnos")
    ):
        wants_fix = any(w in q_low for w in ("fix", "remediat", "cool", "dvfs", "should", "action"))
        brief = _get_chip_brief(target_chip, include_fix=wants_fix)
        lat = brief["latest"]
        pred = brief["pred"]
        fix = brief["fix"]
        top_driver = pred["top_contributors"][0] if pred["top_contributors"] else None
        top_pillar = pred["stress_breakdown"][0] if pred["stress_breakdown"] else None
        lines = [
            f"**{target_chip} Diagnostics (`{lat['regime']}`, {float(lat['runtime_hours']):.0f} h runtime):**",
            f"- **Health & RUL:** **{float(lat['pred_health_score']):.1f}%** ({lat['pred_risk_category']}) | "
            f"RUL **{float(lat['pred_rul_hours']):.1f} h** (90% CI: {float(lat['pred_rul_lower']):.1f}–{float(lat['pred_rul_upper']):.1f} h)",
            f"- **Readings:** `Tj = {float(lat['tj_c']):.1f} °C`, `P = {float(lat['power_w']):.2f} W`, "
            f"`EM = {float(lat['em_stress_index']):.2f}×`, `V = {float(lat['voltage_v']):.2f} V`, `I = {float(lat['current_a']):.2f} A`",
        ]
        if top_pillar:
            lines.append(f"- **Primary Stress Pillar:** {top_pillar['factor']} (**{top_pillar['share_pct']:.1f}%**)")
        if top_driver:
            lines.append(f"- **Top XAI Driver:** {top_driver['label']} (`{top_driver['value']}`, attribution `{top_driver['contribution']:+.2f}`)")
        if fix:
            lines.append(
                f"- **Optimal Remediation ({fix['status']}):** Cuts damage rate by **{fix['impact']['damage_reduction_pct']:.1f}%** "
                f"(Tj `{fix['before']['tj_c']:.1f} → {fix['after']['tj_c']:.1f} °C`, RUL `+{fix['impact']['projected_rul_gain_hours']:.0f} h`)."
            )
        return "\n".join(lines)

    # 9. Critical / Warning / Thermal / Readings
    if any(
        kw in q_low
        for kw in ("critical", "warning", "healthy", "worst", "failing", "risk", "hottest", "temperature", "tj", "em", "readings", "fleet")
    ):
        crit_df = sorted_fleet[sorted_fleet["pred_risk_category"] == "Critical"].head(5)
        warn_df = sorted_fleet[sorted_fleet["pred_risk_category"] == "Warning"].head(5)
        hot = context["hottest_row"]
        em = context["highest_em_row"]
        lines = [
            f"**Fleet Readings ({context['total_chips']} chips):** **{context['healthy_cnt']} Healthy**, "
            f"**{context['warning_cnt']} Warning**, **{context['critical_cnt']} Critical** (Avg Health **{context['avg_health']:.1f}%**).",
            f"- **Thermal / EM Peaks:** Peak `Tj = {float(hot['tj_c']):.1f} °C` (`{hot['chip_id']}`), Peak `EM = {float(em['em_stress_index']):.2f}×` (`{em['chip_id']}`).",
        ]
        if not crit_df.empty:
            lines.append(
                "- **Lowest Critical:** "
                + ", ".join(f"`{r.chip_id}` ({r.pred_health_score:.1f}%, RUL {r.pred_rul_hours:.0f}h)" for r in crit_df.itertuples())
            )
        if not warn_df.empty:
            lines.append(
                "- **Top Recoverable Warning:** "
                + ", ".join(f"`{r.chip_id}` ({r.pred_health_score:.1f}%, {r.regime})" for r in warn_df.itertuples())
            )
        return "\n".join(lines)

    # 10. Evaluation / accuracy / metrics
    if any(
        kw in q_low
        for kw in ("accuracy", "metric", "evaluation", "test", "r2", "r²", "mae", "rmse", "conformal", "coverage", "lstm", "confusion", "false alarm", "model")
    ):
        hs = metrics["health_score"]
        rul = metrics["rul_hours"]
        conf = rul["conformal"]
        rc = metrics["risk_classification"]
        lines = [
            f"**Unseen Test Evaluation ({len(metrics['split']['test_chips'])} held-out chips):**",
            f"- **Health RF:** `R² = {hs['r2']:.4f}`, `MAE = {hs['mae']:.2f}%`, `RMSE = {hs['rmse']:.2f}%`",
            f"- **RUL RF + Conformal:** `R² = {rul['r2']:.4f}`, `MAE = {rul['mae']:.1f} h`, **90% Coverage = {conf['empirical_coverage'] * 100:.2f}%** (mean width `{conf['mean_interval_width']:.1f} h`)",
            f"- **Risk Classifier:** Accuracy **{rc['accuracy'] * 100:.2f}%**, Macro F1 **{rc['f1_macro'] * 100:.2f}%**, Any-Alert FAR **{rc['false_alarm_rate_any_alert'] * 100:.2f}%**",
        ]
        if context["lstm_bench"]:
            ls = context["lstm_bench"]["lstm"]
            lines.append(
                f"- **LSTM Benchmark (no `cumulative_damage`):** Health `R² = {ls['health_score']['r2']:.4f}`, RUL `R² = {ls['rul_hours']['r2']:.4f}`"
            )
        return "\n".join(lines)

    # 11. XAI / Physics drivers
    if any(kw in q_low for kw in ("xai", "explain", "feature", "driver", "arrhenius", "miner", "physics", "cause")):
        g_top = ", ".join(f"{d['label']} ({d['importance_pct']:.2f}%)" for d in context["global_imp"][:3])
        s_top = ", ".join(f"{d['label']} ({d['importance_pct']:.2f}%)" for d in context["stress_imp"][:4])
        return (
            f"**Physics & XAI Drivers:**\n- **Global Health Model:** {g_top}\n- **Operating Stress Drivers:** {s_top}\n"
            "- **Governing Physics:** `P = V·I`, `Tj = Ta + P·RθJA`, Arrhenius thermal aging (`Ea = 0.70 eV`), Black's EM, and Miner's cumulative damage."
        )

    # 12. What-if / Remediation
    if any(kw in q_low for kw in ("what-if", "what if", "simulat", "remediat", "heal", "dvfs", "fix", "recommend", "cool")):
        parts = []
        if context["what_if_result"]:
            wf = context["what_if_result"]
            d = wf["deltas"]
            parts.append(
                f"**What-if Delta:** Health `{wf['baseline']['health_score']:.1f}% → {wf['modified']['health_score']:.1f}%` (`{d['health_score_delta']:+.2f}%`), "
                f"RUL `{d['rul_hours_delta']:+.1f} h`, `Tj` `{d['tj_c_delta']:+.2f} °C`."
            )
        if context["last_fleet_remediation"]:
            fr = context["last_fleet_remediation"]
            parts.append(
                f"**Last Auto-Heal:** {fr['auto_corrected_count']} auto-corrected, {fr['failover_required_count']} failover needed, avg damage cut **{fr['avg_damage_reduction_pct']:.1f}%**."
            )
        parts.append(
            f"There are **{len(context['remediation_logs'])}** remediation records in `{context['storage_mode']}` storage. "
            "For Warning chips, lowering voltage toward `1.20 V`, reducing peak clock/workload via DVFS, and increasing airflow yield the largest RUL gains."
        )
        return "\n".join(parts)

    # 13. Rich project-aware general conversational reply
    return (
        f"In **ChipGuard AI** (currently viewing **{context['active_page']}**), we track **100 Edge/Automotive SoC chips** "
        "using physics-informed degradation models (`Arrhenius`, `Black's EM`, `Miner's rule`), Random Forest + 90% Split Conformal prediction intervals, "
        "Explainable AI, and closed-loop DVFS/cooling auto-remediation.\n\n"
        f"**Current Fleet Snapshot:** {context['healthy_cnt']} Healthy, {context['warning_cnt']} Warning, {context['critical_cnt']} Critical "
        f"(avg health **{context['avg_health']:.1f}%**, avg RUL **{context['avg_rul']:.1f} h**).\n\n"
        "Try asking me things like:\n"
        "- *\"What is a chip / What is ChipGuard AI?\"*\n"
        "- *\"How does Conformal RUL or Auto-Remediation work?\"*\n"
        "- *\"Diagnose CHIP-012\"* or *\"Compare the 4 operating regimes\"*"
    )


def generate_ai_reply(
    user_query: str,
    context: dict[str, Any],
    session_state: Any,
    token: str = "",
    engine: str = "Local",
    chat_history: list[dict[str, str]] | None = None,
) -> str:
    """Reply like ChatGPT using configured cloud assistant or instant project-aware assistant."""
    q = user_query.strip()
    valid_ids = set(cached_chip_ids())
    mentioned_chip = _extract_chip_id(q, valid_ids)
    if mentioned_chip:
        session_state["assistant_focus_chip"] = mentioned_chip

    if token and engine in ("Gemini", "OpenAI"):
        system_prompt = build_llm_system_prompt(
            context, focus_chip_id=mentioned_chip or context["active_chip_id"]
        )
        try:
            if engine == "Gemini":
                return _call_gemini_assistant(token, q, system_prompt, session_state)
            return _call_openai_assistant(
                token, q, system_prompt, chat_history or []
            )
        except Exception:
            return _generate_local_conversational_reply(q, context, session_state, mentioned_chip)

    return _generate_local_conversational_reply(q, context, session_state, mentioned_chip)


def stream_text_chunks(text: str, chunk_words: int = 4) -> Iterator[str]:
    """Yield smooth ChatGPT-like chunks for st.write_stream."""
    import time

    tokens = re.findall(r"\S+\s*", text)
    if not tokens:
        yield text
        return
    for i in range(0, len(tokens), chunk_words):
        yield "".join(tokens[i : i + chunk_words])
        time.sleep(0.012)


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
