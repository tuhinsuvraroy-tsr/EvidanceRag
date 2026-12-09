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
from theme_toggle import theme_toggle  # noqa: E402

st.set_page_config(page_title="EvidenceRAG", page_icon=":material/fact_check:", layout="wide",
                   initial_sidebar_state="auto")
ui.apply_style()
ui.opening_animation()

SOURCE_URL = os.environ.get("EVIDENCERAG_SOURCE_URL")
# AGPL-3.0 §13: users interacting with the app over a network must be offered its source code.
# Every page's URL path (guests and signed-in users see different pages; the theme must hold on all of them).
ALL_PAGE_PATHS = ["/", "/ask", "/documents", "/evaluation", "/system", "/account"]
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
    st.markdown(f'<div class="er-brand">{ui.brand_mark(30)}<span class="er-brand-name">Evidence<span>RAG</span>'
                "</span></div>", unsafe_allow_html=True)
    st.caption("Answers from your PDFs, each sentence tied to the page it came from.")
    if user:
        st.markdown('<p class="er-side-label">Account</p>', unsafe_allow_html=True)
        initial = ui.esc(user["username"][:1].upper())
        st.markdown(f'<div class="er-user"><span class="er-avatar">{initial}</span><div>'
                    f'<div class="er-user-name">{ui.esc(user["username"])}</div>'
                    f'<div class="er-user-mail">{ui.esc(user.get("email") or "")}</div></div></div>',
                    unsafe_allow_html=True)
        st.button("Sign out", on_click=sign_out, use_container_width=True)
    else:
        st.markdown('<p class="er-side-label">Guest</p>', unsafe_allow_html=True)
        if st.button("Sign in or create account", type="primary", use_container_width=True):
            st.switch_page(pages["account"])
    st.markdown('<p class="er-side-label">Appearance</p>', unsafe_allow_html=True)
    theme_toggle(ALL_PAGE_PATHS)
    st.caption(LICENCE_NOTE)

if notice := st.session_state.pop("auth_notice", None):
    st.toast(notice, icon=":material/info:")

# After signing in, continue where the visitor was trying to go (Ask by default).
if user and (target := st.session_state.pop("after_sign_in", None)):
    st.switch_page(pages.get(target, pages["ask"]))

navigation.run()
