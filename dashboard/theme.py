"""Visual theme, risk color helpers, and TechUI-styled HTML card formatters."""

from __future__ import annotations

import textwrap

import streamlit as st

RISK_COLORS: dict[str, str] = {
    "Healthy": "#198754",
    "Warning": "#d97706",
    "Critical": "#dc3545",
}

RISK_BG_COLORS: dict[str, str] = {
    "Healthy": "#d1e7dd",
    "Warning": "#fff3cd",
    "Critical": "#fee0e3",
}

PRIORITY_COLORS: dict[str, str] = {
    "High": "#dc3545",
    "Medium": "#d97706",
    "Low": "#6b5eae",
}

ACCENT_CYAN = "#6b5eae"
ACCENT_BLUE = "#3980c0"
ACCENT_SLATE = "#6c757d"
GRID_COLOR = "#f0f4f6"


def inject_custom_css() -> None:
    """Apply TechUI-inspired styling across sidebar, KPI cards, badges, and panels."""
    st.html(
        textwrap.dedent(
            """
            <style>
            @import url('https://api.fontshare.com/v2/css?f[]=satoshi@400,500,700&display=swap');

            .stApp {
                background-color: #f7f7f7;
                color: #343a40;
                font-family: 'Satoshi', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            }
            section[data-testid="stSidebar"] {
                background-color: #ffffff;
                border-right: 1px solid #e5e7eb;
                box-shadow: none;
            }
            section[data-testid="stSidebar"] p,
            section[data-testid="stSidebar"] span,
            section[data-testid="stSidebar"] label {
                color: #4b5563;
            }
            section[data-testid="stSidebar"] strong {
                color: #111827;
            }
            section[data-testid="stSidebar"] hr {
                border-color: #e5e7eb;
                margin: 0.75rem 0;
            }
            section[data-testid="stSidebar"] .stVerticalBlock {
                gap: 0.35rem !important;
            }
            section[data-testid="stSidebar"] .stButton > button {
                justify-content: flex-start !important;
                text-align: left !important;
                background-color: transparent;
                color: #4b5563;
                border: none;
                border-radius: 0.5rem;
                padding: 0.42rem 0.65rem;
                font-size: 0.92rem;
                font-weight: 500;
                box-shadow: none;
                min-height: 2.25rem;
                transition: background-color 0.15s ease, color 0.15s ease;
            }
            section[data-testid="stSidebar"] .stButton > button > div {
                display: flex !important;
                justify-content: flex-start !important;
                align-items: center !important;
                width: 100% !important;
                gap: 0.55rem !important;
            }
            section[data-testid="stSidebar"] .stButton > button p {
                margin: 0 !important;
                text-align: left !important;
                white-space: nowrap !important;
            }
            section[data-testid="stSidebar"] .stButton > button:hover {
                background-color: #f3f4f6;
                color: #111827;
                border: none;
                box-shadow: none;
            }
            section[data-testid="stSidebar"] .st-key-nav_upload_cta button {
                justify-content: center !important;
                background-color: #18181b !important;
                color: #ffffff !important;
                border-radius: 9999px !important;
                padding: 0.5rem 1.15rem !important;
                font-weight: 600 !important;
                margin-top: 0.35rem;
                margin-bottom: 0.45rem;
                box-shadow: 0 2px 6px rgba(24, 24, 27, 0.18) !important;
            }
            section[data-testid="stSidebar"] .st-key-nav_upload_cta button > div {
                justify-content: center !important;
                width: auto !important;
            }
            section[data-testid="stSidebar"] .st-key-nav_upload_cta button:hover {
                background-color: #27272a !important;
                color: #ffffff !important;
            }
            section[data-testid="stSidebar"] .st-key-nav_upload_cta button span,
            section[data-testid="stSidebar"] .st-key-nav_upload_cta button p {
                color: #ffffff !important;
            }
            section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"],
            section[data-testid="stSidebar"] .nav-active-btn button {
                background-color: #f1f5f9 !important;
                color: #111827 !important;
                font-weight: 600 !important;
                border: none !important;
                box-shadow: none !important;
            }
            section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] span,
            section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] p {
                color: #111827 !important;
                font-weight: 600 !important;
            }
            .block-container,
            [data-testid="stMainBlockContainer"] {
                padding-top: 3.65rem !important;
                padding-bottom: 2.2rem;
            }
            [data-testid="stHeader"] {
                background-color: rgba(255, 255, 255, 0.88);
                backdrop-filter: blur(8px);
                border-bottom: 1px solid #eef1f6;
            }
            .st-key-btn_open_chat button {
                background-color: #6b5eae;
                color: #ffffff;
                border: 1px solid #6b5eae;
                box-shadow: 0 2px 6px rgba(107, 94, 174, 0.28);
            }
            .st-key-btn_open_chat button:hover {
                background-color: #5b5094;
                border-color: #5b5094;
                color: #ffffff;
            }
            .st-key-btn_open_report button {
                background-color: #ffffff;
                color: #343a40;
                border: 1px solid #ccd2d8;
            }
            .stButton > button {
                background-color: #ffffff;
                color: #343a40;
                border: 1px solid #ccd2d8;
                border-radius: 0.25rem;
                font-weight: 500;
                padding: 0.45rem 0.9rem;
                transition: all 0.15s ease;
            }
            .stButton > button:hover {
                background-color: #6b5eae;
                color: #ffffff;
                border-color: #6b5eae;
                box-shadow: 0 2px 6px rgba(107, 94, 174, 0.35);
            }
            .cg-hero {
                background: linear-gradient(120deg, #e1dfef 0%, #eef1f6 62%, #ffffff 100%);
                border: 1px solid #ccd2d8;
                border-left: 4px solid #6b5eae;
                border-radius: 0.35rem;
                padding: 1.05rem 1.35rem;
                margin-bottom: 1rem;
                box-shadow: 0 12px 12px rgba(207, 212, 218, 0.12);
            }
            .cg-hero h1 {
                margin: 0;
                font-size: 1.65rem;
                font-weight: 600;
                color: #343a40;
                letter-spacing: -0.02em;
            }
            .cg-hero p {
                margin: 0.25rem 0 0 0;
                color: #4d5a66;
                font-size: 0.92rem;
            }
            .cg-kpi-card {
                background: #ffffff;
                border: 1px solid #eef1f6;
                border-radius: 0.35rem;
                padding: 0.9rem 1rem;
                height: 100%;
                box-shadow: 0 12px 12px rgba(207, 212, 218, 0.14);
            }
            .cg-kpi-label {
                font-size: 0.74rem;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                color: #72768a;
                font-weight: 600;
                margin-bottom: 0.3rem;
            }
            .cg-kpi-value {
                font-size: 1.65rem;
                font-weight: 700;
                color: #343a40;
                line-height: 1.15;
                font-variant-numeric: tabular-nums;
            }
            .cg-kpi-sub {
                font-size: 0.8rem;
                color: #6c757d;
                margin-top: 0.25rem;
            }
            .cg-badge {
                display: inline-block;
                padding: 0.22em 0.58em;
                border-radius: 50rem;
                font-size: 0.78rem;
                font-weight: 700;
                letter-spacing: 0.01em;
                vertical-align: middle;
            }
            .cg-rec-card {
                background: #ffffff;
                border: 1px solid #eef1f6;
                border-left-width: 4px;
                border-radius: 0.35rem;
                padding: 0.85rem 1rem;
                margin-bottom: 0.65rem;
                box-shadow: 0 12px 12px rgba(207, 212, 218, 0.12);
            }
            .cg-disclaimer {
                background: #e1dfef;
                border: 1px solid #b0cce6;
                border-radius: 0.35rem;
                padding: 0.75rem 1rem;
                color: #343a40;
                font-size: 0.86rem;
                margin-top: 0.75rem;
            }
            .cg-alert-banner {
                background: #fff3cd;
                border: 1px solid #ffe69c;
                border-radius: 0.35rem;
                padding: 0.65rem 0.95rem;
                color: #664d03;
                font-weight: 600;
                margin-bottom: 0.85rem;
            }
            </style>
            """
        ).strip()
    )


def risk_color(risk_category: str) -> str:
    """Return hex color for Healthy / Warning / Critical."""
    return RISK_COLORS.get(risk_category, ACCENT_SLATE)


def classify_health(health_score: float, thresholds: dict[str, float]) -> str:
    """Map a numeric health score to risk label using API thresholds."""
    if health_score >= thresholds["healthy_min"]:
        return "Healthy"
    if health_score >= thresholds["warning_min"]:
        return "Warning"
    return "Critical"


def risk_badge_html(risk_category: str, extra_text: str = "") -> str:
    """Render an inline soft pill badge for a risk category."""
    color = RISK_COLORS.get(risk_category, ACCENT_SLATE)
    bg = RISK_BG_COLORS.get(risk_category, "#eef1f6")
    suffix = f" · {extra_text}" if extra_text else ""
    return (
        f'<span class="cg-badge" style="color:{color}; background:{bg}; '
        f'border:1px solid {color}40;">{risk_category}{suffix}</span>'
    )


def priority_badge_html(priority: str) -> str:
    """Render an inline pill badge for recommendation priority."""
    color = PRIORITY_COLORS.get(priority, ACCENT_SLATE)
    bg_map = {
        "High": "#fee0e3",
        "Medium": "#fff3cd",
        "Low": "#e1dfef",
    }
    bg = bg_map.get(priority, "#eef1f6")
    return (
        f'<span class="cg-badge" style="color:{color}; background:{bg}; '
        f'border:1px solid {color}40;">{priority}</span>'
    )


def kpi_card_html(label: str, value: str, sub: str = "", accent: str = ACCENT_CYAN) -> str:
    """Render a styled TechUI KPI card."""
    sub_html = f'<div class="cg-kpi-sub">{sub}</div>' if sub else ""
    return (
        f'<div class="cg-kpi-card" style="border-top: 3px solid {accent};">'
        f'<div class="cg-kpi-label">{label}</div>'
        f'<div class="cg-kpi-value">{value}</div>'
        f"{sub_html}"
        "</div>"
    )
