"""Home: what EvidenceRAG does, shown with a real example of its answer view. Public — no account needed."""

from __future__ import annotations

import api_client as api
import streamlit as st
import ui

user = api.signed_in_user()

# ----------------------------------------------------------------------------- hero

text_col, _, example_col = st.columns([1.05, 0.08, 1], vertical_alignment="center")
with text_col:
    st.markdown(
        '<div data-enter="1"><p class="er-eyebrow">Evidence-grounded answers</p>'
        '<h1 class="er-hero-title">Answers from your papers, <em>with the page to prove them.</em></h1>'
        '<p class="er-lead">Upload PDFs and ask in plain language. Every sentence of the answer names the passage it '
        "came from, and the original page opens beside it. When your documents don't say, EvidenceRAG tells you "
        "so instead of guessing.</p></div>",
        unsafe_allow_html=True,
    )
    primary, secondary, _ = st.columns([1.1, 1, 0.9])
    if user:
        if primary.button("Ask a question", type="primary", use_container_width=True):
            st.switch_page("views/ask.py")
        if secondary.button("Your documents", use_container_width=True):
            st.switch_page("views/documents.py")
    else:
        if primary.button("Create account", type="primary", use_container_width=True):
            ui.go_to_account("Create account", "documents")
        if secondary.button("Sign in", use_container_width=True):
            ui.go_to_account("Sign in", "ask")
    st.markdown('<p class="er-fact" data-enter="3">Free to use · PDFs up to 20 MB · private to your account</p>',
                unsafe_allow_html=True)

with example_col:
    # The example uses the real text of the project's synthetic test paper.
    st.markdown(
        '<div class="er-frame" data-enter="2">'
        '<p class="er-frame-q">How long was the encoder fine-tuned, and on what hardware?</p>'
        f'{ui.badge("Answered from evidence", "ok")}'
        '<p class="er-frame-s">The encoder was fine-tuned for 3 epochs with a learning rate of 2e-5 on 4 GPUs.'
        '<span class="er-cite">E1</span></p>'
        '<p class="er-frame-s">It reaches a Recall@5 of 0.81 on SciQA-Lite, against 0.64 for BM25.'
        '<span class="er-cite">E2</span></p>'
        '<div class="er-frame-ev"><div class="er-frame-src"><span class="er-cite">E1</span>evidense.pdf · page 2</div>'
        '… The encoder was fine-tuned for <span class="er-mark">3 epochs with a learning rate of 2e-5 on 4 GPUs.'
        "</span></div></div>",
        unsafe_allow_html=True,
    )

# ----------------------------------------------------------------------------- how it works

st.markdown('<hr class="er-rule"><p class="er-section-title">How it works</p>'
            '<p class="er-meta">Three steps, and every answer can be checked against its source.</p>',
            unsafe_allow_html=True)
st.write("")
steps = [
    ("1", "Upload your PDFs", "Text-based PDFs up to 20 MB. Each one is read page by page and split into passages."),
    ("2", "Ask a question", "Across all your documents or just a few. The right search method is chosen for you."),
    ("3", "Check the evidence", "Each sentence cites its passage. Open the original page with one click."),
]
for col, (number, title, text) in zip(st.columns(3, gap="large"), steps, strict=True):
    col.markdown(f'<p class="er-step-n">{number}</p><p class="er-step-t">{title}</p>'
                 f'<p class="er-step-p">{ui.esc(text)}</p>', unsafe_allow_html=True)

# ----------------------------------------------------------------------------- why it is different

st.markdown('<hr class="er-rule"><p class="er-section-title">Built to be trusted</p>', unsafe_allow_html=True)
st.write("")
points = [
    ("Citations are checked", "The model may only cite passages it was given. Numbers must appear in the cited text, "
     "and an answer without a valid citation is held back."),
    ("No answer beats a wrong one", "Answers are marked answered, partial, insufficient evidence or needs "
     "clarification, so you always know how far to trust them."),
    ("Your own library", "Documents and past chats belong to your account. Sign in with e-mail, username or Google "
     "and pick up where you stopped."),
]
for col, (title, text) in zip(st.columns(3, gap="large"), points, strict=True):
    col.markdown(f'<p class="er-step-t">{title}</p><p class="er-step-p">{ui.esc(text)}</p>', unsafe_allow_html=True)

st.markdown('<hr class="er-rule">', unsafe_allow_html=True)
st.caption("Document text is processed by OpenRouter/NVIDIA (search) and Google Gemini (answers); search vectors "
           "(no text) are stored in Pinecone. Please don't upload confidential documents to this public demo.")
