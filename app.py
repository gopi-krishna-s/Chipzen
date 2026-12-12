"""ChipGuard AI — Streamlit Frontend (Member B)."""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="ChipGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

from dashboard.assistant import (  # noqa: E402
    build_executive_summary_text,
    build_overall_review_markdown,
    build_printable_report_html,
    collect_project_context,
    generate_ai_reply,
    resolve_assistant_credentials,
    stream_text_chunks,
)
from dashboard.data_access import cached_risk_thresholds, cached_storage_mode  # noqa: E402
from dashboard.pages import (  # noqa: E402
    render_auto_remediation_page,
    render_chip_analysis_page,
    render_overview_page,
    render_upload_analysis_page,
    render_what_if_page,
    render_xai_evaluation_page,
)
from dashboard.theme import inject_custom_css  # noqa: E402

PAGES = {
    "Upload & Analyze Chip File": render_upload_analysis_page,
    "Overview Dashboard": render_overview_page,
    "Individual Chip Analysis": render_chip_analysis_page,
    "AI Explanation & Model Evaluation": render_xai_evaluation_page,
    "What-if Simulator": render_what_if_page,
    "Auto-Remediation & Self-Healing": render_auto_remediation_page,
}


@st.dialog("ChipGuard AI Assistant", width="medium", position="right", icon=":material/smart_toy:")
def _open_ai_chatbot_dialog(active_page: str) -> None:
    """Right-side drawer personal assistant observing live readings and project context."""
    context = collect_project_context(active_page, st.session_state)

    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = [
            {
                "role": "assistant",
                "content": build_executive_summary_text(context),
            }
        ]

    token, engine = resolve_assistant_credentials(st.session_state, getattr(st, "secrets", None))

    with st.expander("Assistant Connection Settings", expanded=False):
        k_col1, k_col2 = st.columns([2, 1])
        with k_col1:
            st.text_input(
                "Personal Access Token",
                type="password",
                placeholder="Optional cloud assistant token",
                key="assistant_token_input",
            )
        with k_col2:
            st.selectbox(
                "Assistant Engine",
                options=["Auto", "Gemini", "OpenAI"],
                key="assistant_engine_select",
            )
        token, engine = resolve_assistant_credentials(st.session_state, getattr(st, "secrets", None))

    mode_badge = "Cloud Assistant Ready" if token else "Live Telemetry Assistant"
    st.caption(
        f"{mode_badge} · Observing **{active_page}** · {context['total_chips']} chips · "
        f"Avg Health {context['avg_health']:.1f}% · Active `{context['active_chip_id']}`"
    )

    def _queue_prompt(text: str) -> None:
        st.session_state["pending_chat_prompt"] = text

    quick_prompts = [
        ("About Project", "Explain this ChipGuard AI project and how it works"),
        ("What is Chip?", "What is a semiconductor chip in ChipGuard AI?"),
        ("Critical Chips", "Which chips are critical or hottest right now?"),
        ("Diagnose Chip", f"Diagnose {context['active_chip_id']}"),
    ]
    q_cols = st.columns(len(quick_prompts))
    for idx, (btn_label, full_prompt) in enumerate(quick_prompts):
        q_cols[idx].button(
            btn_label,
            key=f"quick_chat_{idx}",
            width="stretch",
            on_click=_queue_prompt,
            args=(full_prompt,),
        )

    pending_prompt = st.session_state.pop("pending_chat_prompt", None)
    if pending_prompt:
        st.session_state["chat_messages"].append({"role": "user", "content": pending_prompt})
        reply = generate_ai_reply(
            pending_prompt,
            context,
            st.session_state,
            token=token,
            engine=engine,
            chat_history=st.session_state["chat_messages"][:-1],
        )
        st.session_state["chat_messages"].append({"role": "assistant", "content": reply})

    chat_box = st.container(height=410, border=True)
    with chat_box:
        for msg in st.session_state["chat_messages"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    if user_input := st.chat_input(
        "Ask anything about chips, this project, live readings, or fixes...",
        key="chipguard_chat_input",
    ):
        st.session_state["chat_messages"].append({"role": "user", "content": user_input})
        reply = generate_ai_reply(
            user_input,
            context,
            st.session_state,
            token=token,
            engine=engine,
            chat_history=st.session_state["chat_messages"][:-1],
        )
        with chat_box:
            with st.chat_message("user"):
                st.markdown(user_input)
            with st.chat_message("assistant"):
                st.write_stream(stream_text_chunks(reply))
        st.session_state["chat_messages"].append({"role": "assistant", "content": reply})

    def _refresh_obs() -> None:
        st.session_state["chat_messages"].append(
            {"role": "assistant", "content": build_executive_summary_text(context)}
        )

    def _clear_chat() -> None:
        st.session_state.pop("gemini_interaction_id", None)
        st.session_state["chat_messages"] = [
            {"role": "assistant", "content": build_executive_summary_text(context)}
        ]

    act_c1, act_c2 = st.columns(2)
    with act_c1:
        st.button(
            "Refresh Live Observation",
            icon=":material/refresh:",
            width="stretch",
            key="chat_refresh_btn",
            on_click=_refresh_obs,
        )
    with act_c2:
        st.button(
            "Clear Chat",
            icon=":material/delete:",
            width="stretch",
            key="chat_clear_btn",
            on_click=_clear_chat,
        )


@st.dialog("Print & Save ChipGuard AI Review", width="large", icon=":material/print:")
def _open_print_review_dialog(active_page: str) -> None:
    """Modal displaying print-ready overall review, live readings, and AI findings."""
    context = collect_project_context(active_page, st.session_state)
    chat_messages = st.session_state.get("chat_messages", [])
    report_md = build_overall_review_markdown(context, chat_messages)
    report_html = build_printable_report_html(context, chat_messages)

    st.caption(
        "Includes live fleet readings, at-risk watchlist, unseen-test model metrics, and AI Assistant observations. "
        "Click **Print / Save as PDF** inside the preview or download a copy below."
    )
    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "Download Printable Report (.html)",
            data=report_html,
            file_name="chipguard_ai_review_report.html",
            mime="text/html",
            icon=":material/download:",
            width="stretch",
            key="dl_report_html",
        )
    with dl2:
        st.download_button(
            "Download Review Summary (.md)",
            data=report_md,
            file_name="chipguard_ai_review_report.md",
            mime="text/markdown",
            icon=":material/description:",
            width="stretch",
            key="dl_report_md",
        )

    st.iframe(
        report_html,
        width="stretch",
        height=540,
        alt="Printable ChipGuard AI overall telemetry and diagnostic review report",
    )


def main() -> None:
    inject_custom_css()
    thresholds = cached_risk_thresholds()

    NAV_ITEMS: list[tuple[str, str, str]] = [
        ("Overview Dashboard", "Overview", ":material/language:"),
        ("Individual Chip Analysis", "Chip Analysis", ":material/memory:"),
        ("AI Explanation & Model Evaluation", "AI Explanation", ":material/bar_chart:"),
        ("What-if Simulator", "What-if Simulator", ":material/tune:"),
        ("Auto-Remediation & Self-Healing", "Auto-Remediation", ":material/build:"),
    ]

    def _set_page(target: str) -> None:
        st.session_state["selected_page"] = target

    if "selected_page" not in st.session_state:
        st.session_state["selected_page"] = "Upload & Analyze Chip File"

    with st.sidebar:
        st.html(
            "<style>"
            "section[data-testid='stSidebar'] [data-testid='stSidebarHeader']{padding:0.5rem 0.6rem 0 0.9rem !important;min-height:1.75rem !important;height:1.75rem !important;margin-bottom:0 !important;}"
            "section[data-testid='stSidebar'] [data-testid='stSidebarUserContent']{padding-top:0.25rem !important;padding-left:0.95rem !important;padding-right:0.95rem !important;}"
            "</style>"
        )
        st.html(
            '<div style="font-size:1.55rem; font-weight:700; color:#111827; margin:0.1rem 0 0.15rem 0; line-height:1.2;">'
            'ChipGuard AI'
            '</div>'
        )
        st.caption("Semiconductor Health & Reliability")

        st.button(
            "Upload Chip File",
            icon=":material/add:",
            key="nav_upload_cta",
            width="content",
            on_click=_set_page,
            args=("Upload & Analyze Chip File",),
        )

        for page_name, nav_label, icon_name in NAV_ITEMS:
            is_active = st.session_state["selected_page"] == page_name
            st.button(
                nav_label,
                icon=icon_name,
                key=f"nav_{page_name}",
                type="primary" if is_active else "secondary",
                width="stretch",
                on_click=_set_page,
                args=(page_name,),
            )

        selected_page = st.session_state["selected_page"]
        st.divider()
        st.markdown("**Risk Thresholds**")
        st.html(
            f"<div style='font-size:0.84rem; line-height:1.7; color:#4b5563;'>"
            f"<span style='color:#198754; font-weight:700;'>● Healthy</span>: &ge; {thresholds['healthy_min']:.0f}%<br>"
            f"<span style='color:#d97706; font-weight:700;'>● Warning</span>: {thresholds['warning_min']:.0f}–{thresholds['healthy_min'] - 0.1:.1f}%<br>"
            f"<span style='color:#dc3545; font-weight:700;'>● Critical</span>: &lt; {thresholds['warning_min']:.0f}%"
            f"</div>"
        )
        st.divider()
        storage_mode = cached_storage_mode()
        mode_label = "Cloud Firestore" if storage_mode == "firebase_firestore" else "Local Fallback"
        st.caption(f"Backend Storage: {mode_label}")

    toolbar = st.container(horizontal=True, horizontal_alignment="right", gap="small")
    with toolbar:
        open_report = st.button(
            "Print / Save Review",
            icon=":material/print:",
            key="btn_open_report",
        )
        open_chat = st.button(
            "AI Chatbot",
            icon=":material/smart_toy:",
            key="btn_open_chat",
        )

    st.html(
        f'<div class="cg-hero">'
        f'<h1>ChipGuard AI — {selected_page}</h1>'
        f'<p>Explainable semiconductor health monitoring, 90% conformal RUL bounds, and physics-guided stress simulation.</p>'
        f'</div>'
    )

    PAGES[selected_page]()

    if open_chat:
        _open_ai_chatbot_dialog(selected_page)
    elif open_report:
        _open_print_review_dialog(selected_page)


if __name__ == "__main__":
    main()
