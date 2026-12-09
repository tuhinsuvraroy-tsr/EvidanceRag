"""Home: what EvidenceRAG does, how it works, and where to start. Public — no account needed."""

from __future__ import annotations

import api_client as api
import streamlit as st
import ui

user = api.signed_in_user()

st.title("Answers from your PDFs — with the evidence to prove them")
st.markdown(
    '<p class="er-lead">EvidenceRAG answers questions about your research papers and documents. Every sentence '
    "cites the exact passage it came from, every citation is checked, and when the documents do not contain the "
    "answer it says so instead of guessing.</p>",
    unsafe_allow_html=True,
)

cta1, cta2, _ = st.columns([1.2, 1, 2.6])
if user:
    st.markdown(f"Welcome back, **{ui.esc(user['username'])}**. Your documents and chats are where you left them.")
    if cta1.button("Ask a question", type="primary", use_container_width=True):
        st.switch_page("views/ask.py")
    if cta2.button("Upload documents", use_container_width=True):
        st.switch_page("views/documents.py")
else:
    if cta1.button("Create account", type="primary", use_container_width=True):
        ui.go_to_account("Create account", "documents")
    if cta2.button("Sign in", use_container_width=True):
        ui.go_to_account("Sign in", "ask")

st.write("")
features = [
    (":material/fact_check:", "Checked citations",
     "The model may only cite passages it was given. Unknown citations are flagged, numbers must appear in the "
     "cited text, and you can open the original page behind every citation."),
    (":material/block:", "Says “not enough evidence”",
     "Answers are labelled answered, partial, insufficient evidence or ambiguous — no confident guesses when the "
     "documents are silent."),
    (":material/lock:", "Your private workspace",
     "Sign in with your e-mail or username. Your documents and saved chats are visible only to you and are still "
     "there next time."),
    (":material/analytics:", "Measured, not assumed",
     "A separate evaluation framework measures retrieval and citation quality with confidence intervals."),
]
for row in (features[:2], features[2:]):
    for col, (icon, title, text) in zip(st.columns(2, gap="medium"), row, strict=True):
        with col, st.container(border=True):
            st.markdown(f"##### {icon} {title}")
            st.markdown(f'<p class="er-meta">{ui.esc(text)}</p>', unsafe_allow_html=True)

st.write("")
st.markdown("#### How it works")
steps = [
    ("1", "Upload PDFs", "Text-based PDFs up to 20 MB. Each one is read page by page and split into passages."),
    ("2", "Ask a question", "Across all your documents or just a few. Passages are found by meaning and keywords."),
    ("3", "Check the evidence", "Each sentence shows its source passage. Open the original page in one click."),
]
for col, (number, title, text) in zip(st.columns(3, gap="medium"), steps, strict=True):
    col.markdown(f'<div class="er-step"><span class="er-step-n">{number}</span><div><strong>{title}</strong>'
                 f'<p class="er-meta">{ui.esc(text)}</p></div></div>', unsafe_allow_html=True)

st.divider()
st.caption("Privacy: document text and questions are processed with Google Gemini, and search vectors (no text) are "
           "stored in Pinecone. Do not upload confidential documents to this public demo.")
