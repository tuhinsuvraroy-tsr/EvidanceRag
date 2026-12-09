"""EvidenceRAG Streamlit frontend (entry point).

Run:  streamlit run frontend/app.py
"""

from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

import api_client as api  # noqa: E402
import ui  # noqa: E402

st.set_page_config(page_title="EvidenceRAG", page_icon=":material/fact_check:", layout="wide",
                   initial_sidebar_state="expanded")
ui.apply_style()

SOURCE_URL = os.environ.get("EVIDENCERAG_SOURCE_URL")
# AGPL-3.0 §13: users interacting with the app over a network must be offered its source code.
LICENCE_NOTE = f"[Source code]({SOURCE_URL}) · AGPL-3.0" if SOURCE_URL else "Licensed under AGPL-3.0"


def sign_in_screen() -> None:
    """Sign in or create an account. Documents and chats are private to each account."""
    _, middle, _ = st.columns([1, 1.3, 1])
    with middle:
        st.title("EvidenceRAG")
        st.markdown('<p class="er-subtitle">Evidence-grounded answers from your PDFs, with page-level citations. '
                    "Sign in to see your documents and past chats.</p>", unsafe_allow_html=True)
        if notice := st.session_state.pop("auth_notice", None):
            st.info(notice, icon=":material/info:")
        try:
            options = api.auth_options()
        except api.ApiError as exc:
            ui.show_api_error(exc)
            return
        tabs = st.tabs(["Sign in", "Create account"] if options["signup_open"] else ["Sign in"])
        with tabs[0], st.form("sign-in"):
            username = st.text_input("Username", autocomplete="username")
            password = st.text_input("Password", type="password", autocomplete="current-password")
            if st.form_submit_button("Sign in", type="primary", use_container_width=True):
                try:
                    st.session_state.auth = api.login(username, password)
                    st.rerun()
                except api.ApiError as exc:
                    ui.show_api_error(exc)
        if options["signup_open"]:
            with tabs[1], st.form("sign-up"):
                new_username = st.text_input("Username", help="3–32 characters: lowercase letters, digits, '.', '-' "
                                             "or '_'.", autocomplete="username")
                new_password = st.text_input("Password", type="password", help="At least 8 characters.",
                                             autocomplete="new-password")
                confirm = st.text_input("Confirm password", type="password", autocomplete="new-password")
                code = (st.text_input("Sign-up code", type="password", help="Ask the owner of this deployment.")
                        if options["signup_code_required"] else None)
                if st.form_submit_button("Create account", type="primary", use_container_width=True):
                    if new_password != confirm:
                        st.error("The passwords do not match.", icon=":material/error:")
                    else:
                        try:
                            st.session_state.auth = api.register(new_username, new_password, code)
                            st.rerun()
                        except api.ApiError as exc:
                            ui.show_api_error(exc)
        st.caption("Your password is stored only as a salted hash. Do not upload confidential documents to a "
                   "public demo.")
        st.caption(LICENCE_NOTE)


def sign_out() -> None:
    with contextlib.suppress(api.ApiError):  # the session is dropped locally either way
        api.logout()
    for key in list(st.session_state.keys()):
        if key != "client_id":
            del st.session_state[key]


if api.signed_in_user() is None:
    sign_in_screen()
else:
    pages = [
        st.Page("views/ask.py", title="Ask", icon=":material/question_answer:", default=True),
        st.Page("views/documents.py", title="Documents", icon=":material/description:"),
        st.Page("views/evaluation.py", title="Evaluation", icon=":material/analytics:"),
        st.Page("views/system.py", title="System & privacy", icon=":material/shield:"),
    ]
    with st.sidebar:
        st.markdown("### EvidenceRAG")
        st.caption("Evidence-grounded answers from your PDFs, with page-level citations.")
        who, out = st.columns([3, 2], vertical_alignment="center")
        who.markdown(f"Signed in as **{ui.esc(api.signed_in_user()['username'])}**")
        out.button("Sign out", on_click=sign_out, use_container_width=True)
        st.caption(LICENCE_NOTE)
    st.navigation(pages).run()
