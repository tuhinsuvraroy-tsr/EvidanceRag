"""EvidenceRAG Streamlit frontend (entry point).

Run:  streamlit run frontend/app.py
"""

from __future__ import annotations

import hmac
import os
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

import ui  # noqa: E402

st.set_page_config(page_title="EvidenceRAG", page_icon=":material/fact_check:", layout="wide",
                   initial_sidebar_state="expanded")
ui.apply_style()


def password_gate() -> bool:
    expected = os.environ.get("EVIDENCERAG_APP_PASSWORD")
    if not expected or st.session_state.get("authenticated"):
        return True
    left, middle, right = st.columns([1, 1.2, 1])
    with middle:
        st.title("EvidenceRAG")
        st.markdown('<p class="er-subtitle">This demo is password-protected.</p>', unsafe_allow_html=True)
        with st.form("login"):
            supplied = st.text_input("Password", type="password")
            if st.form_submit_button("Sign in", type="primary", use_container_width=True):
                if hmac.compare_digest(supplied.encode(), expected.encode()):
                    st.session_state.authenticated = True
                    st.rerun()
                st.error("Incorrect password.")
    return False


if password_gate():
    pages = [
        st.Page("views/ask.py", title="Ask", icon=":material/question_answer:", default=True),
        st.Page("views/documents.py", title="Documents", icon=":material/description:"),
        st.Page("views/evaluation.py", title="Evaluation", icon=":material/analytics:"),
        st.Page("views/system.py", title="System & privacy", icon=":material/shield:"),
    ]
    with st.sidebar:
        st.markdown("### EvidenceRAG")
        st.caption("Evidence-grounded answers from your PDFs, with page-level citations.")
        source = os.environ.get("EVIDENCERAG_SOURCE_URL")
        # AGPL-3.0 §13: users interacting with the app over a network must be offered its source code.
        st.caption(f"[Source code]({source}) · AGPL-3.0" if source else "Licensed under AGPL-3.0")
    st.navigation(pages).run()
