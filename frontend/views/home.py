"""Home: what EvidenceRAG does, shown with its own answer view. Public — no account needed."""

from __future__ import annotations

import api_client as api
import streamlit as st
import ui

user = api.signed_in_user()

# ----------------------------------------------------------------------------- hero

text_col, frame_col = st.columns([1, 1.08], gap="large", vertical_alignment="center")
with text_col:
    st.markdown(
        '<div data-enter="1"><p class="er-eyebrow">Evidence-grounded answers</p>'
        '<h1 class="er-hero-title">Answers from your papers, <em>tied to the page they came from.</em></h1>'
        '<p class="er-lead">Upload PDFs and ask in plain language. Every sentence of the answer cites the passage '
        "it was written from, and the original page opens beside it. When your documents don't say, EvidenceRAG "
        "tells you so.</p></div>",
        unsafe_allow_html=True,
    )
    primary, secondary, _ = st.columns([1.15, 1, 0.6])
    if user:
        if primary.button("Ask a question", type="primary", use_container_width=True):
            st.switch_page("views/ask.py")
        if secondary.button("Open documents", use_container_width=True):
            st.switch_page("views/documents.py")
    else:
        if primary.button("Create account", type="primary", use_container_width=True):
            ui.go_to_account("Create account", "documents")
        if secondary.button("Sign in", use_container_width=True):
            ui.go_to_account("Sign in", "ask")
    st.markdown('<p class="er-fact" data-enter="3"><b>PDF up to 20 MB</b> · <b>page-level citations</b> · '
                "<b>private to your account</b></p>", unsafe_allow_html=True)

with frame_col:
    st.markdown(
        '<div class="er-frame" data-enter="2">'
        '<div class="er-frame-bar"><span class="er-frame-dot"></span><span class="er-frame-dot"></span>'
        '<span class="er-frame-dot"></span><span class="er-frame-title">Ask · collection: thesis-papers</span></div>'
        '<div class="er-frame-body"><div class="er-frame-main">'
        '<p class="er-frame-q">How long was the encoder fine-tuned, and on what hardware?</p>'
        f'{ui.badge("Answered from evidence", "ok")}'
        '<p class="er-frame-s">The encoder was fine-tuned for 3 epochs with a learning rate of 2e-5'
        '<span class="er-cite">E1</span></p>'
        '<p class="er-frame-s">Training ran on 4 GPUs<span class="er-cite">E1</span></p>'
        '<p class="er-frame-s">On SciQA-Lite it reaches a Recall@5 of 0.81, against 0.64 for BM25'
        '<span class="er-cite">E2</span></p>'
        '<div class="er-frame-check"><span>labels valid</span><span>numbers found</span><span>2 sources</span></div>'
        '</div><div class="er-frame-side">'
        '<div class="er-frame-ev cited"><div class="er-frame-src"><span class="er-cite">E1</span>evidense.pdf · p. 2'
        '</div>EviDense encodes passages with a bi-encoder … The encoder was fine-tuned for '
        '<span class="er-mark">3 epochs with a learning rate of 2e-5 on 4 GPUs.</span></div>'
        '<div class="er-frame-ev cited"><div class="er-frame-src"><span class="er-cite">E2</span>evidense.pdf · p. 3'
        '</div>EviDense reaches a <span class="er-mark">Recall@5 of 0.81</span>, compared with 0.64 for BM25.</div>'
        '<div class="er-frame-ev"><div class="er-frame-src">notes.pdf · p. 1 · not cited</div>'
        "SciQA-Lite contains 1,200 questions over 300 papers.</div>"
        "</div></div></div>",
        unsafe_allow_html=True,
    )

# ----------------------------------------------------------------------------- how an answer is checked

st.write("")
st.write("")
st.markdown(
    '<p class="er-eyebrow">The pipeline</p><p class="er-section-title">How every answer is checked</p>'
    '<p class="er-meta">Five steps run for each question. The model never sees page numbers: it cites passage labels, '
    "and the app maps each label back to the document and page.</p>"
    '<div class="er-pipe">'
    '<div class="er-pipe-step"><div class="er-pipe-node">01</div><p class="er-pipe-name">Read</p>'
    '<p class="er-pipe-text">Pages in reading order, headers and footers removed, split into passages.</p></div>'
    '<div class="er-pipe-step"><div class="er-pipe-node">02</div><p class="er-pipe-name">Retrieve</p>'
    '<p class="er-pipe-text">By meaning, by keyword, or both, chosen for each question.</p></div>'
    '<div class="er-pipe-step"><div class="er-pipe-node">03</div><p class="er-pipe-name">Label</p>'
    '<p class="er-pipe-text">Each passage handed to the model as E1, E2, …</p></div>'
    '<div class="er-pipe-step"><div class="er-pipe-node">04</div><p class="er-pipe-name">Validate</p>'
    '<p class="er-pipe-text">Unknown labels removed, numbers checked against the cited text.</p></div>'
    '<div class="er-pipe-step"><div class="er-pipe-node">05</div><p class="er-pipe-name">Answer</p>'
    '<p class="er-pipe-text">Or a plain "insufficient evidence" when nothing supports one.</p></div>'
    "</div>",
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------- what you get

st.write("")
st.write("")
pillars = [
    ("01", "Open the source", "Every citation links to the original page of the PDF, so checking takes one click, "
     "not a search through the file."),
    ("02", "No answer beats a wrong one", "Answers are marked answered, partial, insufficient evidence or ambiguous. "
     "An answer without a valid citation is held back."),
    ("03", "Your own library", "Documents and past chats belong to your account. Sign in with your e-mail or "
     "username and pick up where you stopped."),
]
for col, (number, title, text) in zip(st.columns(3, gap="large"), pillars, strict=True):
    col.markdown(f'<div class="er-pillar"><p class="er-pillar-n">{number}</p><p class="er-pillar-t">{title}</p>'
                 f'<p class="er-pillar-p">{ui.esc(text)}</p></div>', unsafe_allow_html=True)

st.write("")
st.divider()
st.caption("Document text and questions are processed by Google Gemini; search vectors (no text) are stored in "
           "Pinecone. Please don't upload confidential documents to this public demo.")
