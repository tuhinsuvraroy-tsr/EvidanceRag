"""Shared presentation helpers: stylesheet, status badges, formatting."""

from __future__ import annotations

import html

import streamlit as st

CSS = """
<style>
:root {
  --er-ink: #1f2933; --er-muted: #5b6672; --er-line: #e3e6ea; --er-surface: #ffffff; --er-canvas: #f7f8f9;
  --er-accent: #1d5c63; --er-accent-soft: #e6f0f1;
  --er-ok: #1e6b3a; --er-ok-soft: #e7f3eb; --er-warn: #8a5a00; --er-warn-soft: #fbf1dc;
  --er-bad: #9b2c2c; --er-bad-soft: #fbe9e9; --er-info: #34495e; --er-info-soft: #eceff3;
}
.block-container { max-width: 1240px; padding-top: 2.2rem; padding-bottom: 4rem; }
h1 { font-size: 1.65rem !important; font-weight: 650 !important; letter-spacing: -0.01em; }
h2 { font-size: 1.2rem !important; font-weight: 620 !important; }
h3 { font-size: 1.02rem !important; font-weight: 620 !important; }
p, li, label, .stMarkdown { font-size: 0.97rem; line-height: 1.55; }
.er-subtitle { color: var(--er-muted); margin-top: -0.6rem; margin-bottom: 1.2rem; }
.er-badge { display: inline-block; padding: 0.12rem 0.55rem; border-radius: 999px; font-size: 0.8rem;
  font-weight: 600; border: 1px solid transparent; white-space: nowrap; }
.er-badge.ok   { color: var(--er-ok);   background: var(--er-ok-soft);   border-color: #c7e2d0; }
.er-badge.warn { color: var(--er-warn); background: var(--er-warn-soft); border-color: #eed9a8; }
.er-badge.bad  { color: var(--er-bad);  background: var(--er-bad-soft);  border-color: #efc7c7; }
.er-badge.info { color: var(--er-info); background: var(--er-info-soft); border-color: #d5dbe3; }
.er-answer { background: var(--er-surface); border: 1px solid var(--er-line); border-radius: 10px;
  padding: 1.1rem 1.25rem; }
.er-sentence { margin: 0 0 0.55rem 0; color: var(--er-ink); font-size: 1.0rem; line-height: 1.6; }
.er-cite { display: inline-block; margin-left: 0.25rem; padding: 0 0.38rem; border-radius: 5px;
  background: var(--er-accent-soft); color: var(--er-accent); font-size: 0.78rem; font-weight: 650;
  vertical-align: 1px; font-variant-numeric: tabular-nums; }
.er-flag { color: var(--er-warn); font-size: 0.82rem; margin-left: 0.3rem; }
.er-meta { color: var(--er-muted); font-size: 0.84rem; }
.er-evidence-head { font-size: 0.86rem; color: var(--er-ink); font-weight: 600; }
.er-evidence-head .er-cite { margin-left: 0; margin-right: 0.35rem; }
.er-passage { font-size: 0.9rem; line-height: 1.55; color: var(--er-ink); white-space: pre-wrap; }
.er-note { border-left: 3px solid var(--er-line); padding: 0.4rem 0.8rem; color: var(--er-muted);
  font-size: 0.88rem; margin: 0.6rem 0; }
.er-lead { font-size: 1.08rem; line-height: 1.6; color: var(--er-muted); max-width: 760px; margin: -0.3rem 0 1.2rem 0; }
.er-step { display: flex; gap: 0.75rem; align-items: flex-start; }
.er-step-n { flex: none; width: 1.9rem; height: 1.9rem; border-radius: 999px; background: var(--er-accent-soft);
  color: var(--er-accent); font-weight: 700; display: inline-flex; align-items: center; justify-content: center; }
.er-step p { margin: 0.15rem 0 0 0; }
:focus-visible { outline: 2px solid var(--er-accent) !important; outline-offset: 2px; }
[data-testid="stSidebarNav"] a span { font-size: 0.95rem; }
</style>
"""

STATUS_LABELS = {
    "answered": ("Answered from evidence", "ok"),
    "partial": ("Partially answered", "warn"),
    "insufficient_evidence": ("Insufficient evidence", "info"),
    "ambiguous": ("Needs clarification", "warn"),
    "error": ("Could not answer", "bad"),
}
DOC_STATUS = {
    "ready": ("Ready", "ok"),
    "processing": ("Processing", "info"),
    "pending": ("Queued", "info"),
    "failed": ("Failed", "bad"),
    "deleting": ("Deleting", "warn"),
}


def apply_style() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def badge(text: str, tone: str) -> str:
    return f'<span class="er-badge {tone}">{html.escape(text)}</span>'


def esc(text: str | None) -> str:
    return html.escape(text or "")


def pages_label(start: int, end: int) -> str:
    return f"p. {start}" if start == end else f"pp. {start}–{end}"


def header(title: str, subtitle: str) -> None:
    st.title(title)
    st.markdown(f'<p class="er-subtitle">{esc(subtitle)}</p>', unsafe_allow_html=True)


def show_api_error(exc: Exception) -> None:
    st.error(str(exc), icon=":material/error:")


def go_to_account(mode: str, then: str) -> None:
    """Open the sign-in page in ``mode`` ("Sign in" / "Create account"); return to page ``then`` afterwards."""
    st.session_state.auth_mode = mode
    st.session_state.after_sign_in = then
    st.switch_page("views/account.py")


def sign_in_prompt(action: str, then: str, key: str) -> None:
    """Tell a guest that ``action`` needs an account, with buttons to sign in or sign up."""
    with st.container(border=True):
        st.markdown(f"**Please sign in or create an account to {esc(action)}.**")
        st.caption("An account keeps your documents and chats private, and they are still there next time you "
                   "sign in.")
        left, right, _ = st.columns([1, 1, 2])
        if left.button("Create account", type="primary", use_container_width=True, key=f"{key}-signup"):
            go_to_account("Create account", then)
        if right.button("Sign in", use_container_width=True, key=f"{key}-signin"):
            go_to_account("Sign in", then)
