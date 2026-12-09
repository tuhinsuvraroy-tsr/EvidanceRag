"""EvidenceRAG Streamlit frontend (entry point).

Run:  streamlit run frontend/app.py

Visitors land on the public Home page. Ask and Documents are visible to everyone, but asking a question or
uploading a file needs an account; Evaluation and System pages are shown after signing in.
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


def sign_out() -> None:
    with contextlib.suppress(api.ApiError):  # the session is dropped locally either way
        api.logout()
    for key in list(st.session_state.keys()):
        if key != "client_id":
            del st.session_state[key]


user = api.signed_in_user()
pages = {
    "home": st.Page("views/home.py", title="Home", icon=":material/home:", default=True),
    "ask": st.Page("views/ask.py", title="Ask", icon=":material/question_answer:"),
    "documents": st.Page("views/documents.py", title="Documents", icon=":material/description:"),
}
if user:
    pages["evaluation"] = st.Page("views/evaluation.py", title="Evaluation", icon=":material/analytics:")
    pages["system"] = st.Page("views/system.py", title="System & privacy", icon=":material/shield:")
else:
    pages["account"] = st.Page("views/account.py", title="Sign in", icon=":material/login:")

navigation = st.navigation(list(pages.values()))

with st.sidebar:
    st.markdown("### EvidenceRAG")
    st.caption("Evidence-grounded answers from your PDFs, with page-level citations.")
    if user:
        who, out = st.columns([3, 2], vertical_alignment="center")
        who.markdown(f"Signed in as **{ui.esc(user['username'])}**")
        out.button("Sign out", on_click=sign_out, use_container_width=True)
    else:
        st.caption("You are browsing as a guest.")
        if st.button("Sign in or create account", type="primary", use_container_width=True):
            st.switch_page(pages["account"])
    st.caption(LICENCE_NOTE)

if notice := st.session_state.pop("auth_notice", None):
    st.toast(notice, icon=":material/info:")

# After signing in, continue where the visitor was trying to go (Ask by default).
if user and (target := st.session_state.pop("after_sign_in", None)):
    st.switch_page(pages.get(target, pages["ask"]))

navigation.run()
