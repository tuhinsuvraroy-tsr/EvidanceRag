"""Ask: question → answer with citations, and the evidence that was retrieved."""

from __future__ import annotations

import api_client as api
import streamlit as st
import ui

ui.header("Ask your documents", "Answers come only from passages found in your documents, and every sentence names "
          "its source. Chats are saved to your account.")


@st.dialog("Source page", width="large")
def show_page(doc_id: str, filename: str, page: int, passage: str) -> None:
    st.markdown(f"**{ui.esc(filename)}** · page {page}")
    image_tab, text_tab, passage_tab = st.tabs(["Original page", "Extracted page text", "Cited passage"])
    try:
        with image_tab:
            st.image(api.page_image(doc_id, page), use_container_width=True)
        with text_tab:
            st.markdown(f'<div class="er-passage">{ui.esc(api.page_text(doc_id, page)["text"])}</div>',
                        unsafe_allow_html=True)
    except api.ApiError as exc:
        ui.show_api_error(exc)
    with passage_tab:
        st.caption("The exact chunk given to the model. It may continue on the next page.")
        st.markdown(f'<div class="er-passage">{ui.esc(passage)}</div>', unsafe_allow_html=True)


# ----------------------------------------------------------------------------- guests

if api.signed_in_user() is None:
    with st.form("ask-guest", border=False):
        st.text_area("Your question", height=90, max_chars=2000,
                     placeholder="e.g. Which dataset was used for evaluation, and what were the results?")
        if st.form_submit_button("Ask", type="primary"):
            st.session_state.guest_prompt_ask = True
    if st.session_state.get("guest_prompt_ask"):
        ui.sign_in_prompt("ask questions about your documents", then="ask", key="ask")
    else:
        st.markdown('<div class="er-note">Questions are answered from documents you upload to your account. '
                    "Sign in or create a free account to start.</div>", unsafe_allow_html=True)
    st.stop()

# ----------------------------------------------------------------------------- chats (saved per account)


def start_new_chat() -> None:
    st.session_state.conv_id = None
    st.session_state.current = None


def open_chat(conv_id: str) -> None:
    st.session_state.conv_id = conv_id
    st.session_state.current = None  # show the chat's latest answer


@st.dialog("Delete chat")
def confirm_delete_chat(conv: dict) -> None:
    st.markdown(f"Delete the chat **{ui.esc(conv['title'])}**?")
    st.markdown("Its questions and answers are removed permanently. Your documents are not affected.")
    left, right = st.columns(2)
    if left.button("Cancel", use_container_width=True):
        st.rerun()
    if right.button("Delete chat", type="primary", use_container_width=True):
        try:
            api.delete_conversation(conv["conv_id"])
            start_new_chat()
        except api.ApiError as exc:
            st.session_state.chat_error = str(exc)
        st.rerun()


try:
    chats = api.conversations()
except api.ApiError as exc:
    ui.show_api_error(exc)
    chats = []

conv_id = st.session_state.get("conv_id")
active_chat = next((c for c in chats if c["conv_id"] == conv_id), None)
messages: list[dict] = []
if conv_id and active_chat is None:
    start_new_chat()  # the chat was deleted (or belongs to an earlier sign-in)
    conv_id = None
elif conv_id:
    try:
        messages = api.conversation(conv_id)["messages"]
    except api.ApiError as exc:
        ui.show_api_error(exc)
if messages and st.session_state.get("current") is None:
    st.session_state.current = {**messages[-1]["result"], "message_id": messages[-1]["message_id"]}

with st.sidebar:
    st.markdown('<p class="er-side-label">Chats</p>', unsafe_allow_html=True)
    st.button("New chat", on_click=start_new_chat, use_container_width=True, icon=":material/add:")
    if not chats:
        st.caption("Questions you ask are saved here, ready for next time.")
    for chat in chats:
        title = chat["title"] if len(chat["title"]) <= 38 else chat["title"][:37] + "…"
        active = chat["conv_id"] == conv_id
        st.button(title, key=f"chat-{chat['conv_id']}", on_click=open_chat, args=(chat["conv_id"],),
                  use_container_width=True, type="secondary" if active else "tertiary",
                  icon=":material/chat_bubble:" if active else ":material/chat_bubble_outline:",
                  help=f"{chat['n_messages']} question(s) · last used {chat['updated_at'][:16].replace('T', ' ')} UTC")
    if active_chat and st.button("Delete this chat", use_container_width=True, type="tertiary",
                                 icon=":material/delete_outline:"):
        confirm_delete_chat(active_chat)

if msg := st.session_state.pop("chat_error", None):
    st.error(msg, icon=":material/error:")

# ----------------------------------------------------------------------------- scope controls

try:
    collections = api.collections()
except api.ApiError as exc:
    ui.show_api_error(exc)
    st.stop()

submitted = False
if not collections:
    st.info("No documents yet. Upload PDFs on the **Documents** page to start asking questions.")
    st.page_link("views/documents.py", label="Go to Documents", icon=":material/arrow_forward:")
else:
    scope_col, docs_col, model_col, depth_col = st.columns([1, 1.6, 1.35, 1.45], vertical_alignment="bottom")
    with scope_col:
        names = sorted(collections)
        collection = st.selectbox("Collection", names, index=names.index("default") if "default" in names else 0,
                                  help="Questions are answered only from documents in this collection.")
    ready_docs = [d for d in api.documents(collection) if d["status"] == "ready"]
    with docs_col:
        labels = {d["doc_id"]: d["filename"] for d in ready_docs}
        chosen = st.multiselect("Limit to documents (optional)", list(labels), format_func=labels.get,
                                placeholder=f"All {len(ready_docs)} ready document(s)")
    with depth_col:
        depth = st.segmented_control(
            "Answer depth", list(ui.DEPTH_PASSAGES), default="Medium", key="answer_depth",
            help="How much of your documents the model reads before answering. Low: one quick fact. "
                 "Medium: most questions. High: broad questions or comparisons across several papers.",
        ) or "Medium"
    top_k = ui.DEPTH_PASSAGES[depth]
    with model_col:
        try:
            available_models = api.models()
        except api.ApiError:
            available_models = []
        choices = {"auto": "Automatic"}
        for m in available_models:
            label = ui.model_label(m["model"]) + f" · {ui.PROVIDER_LABELS.get(m['provider'], m['provider'])}"
            if not m["available"]:
                label += " (limit reached)"
            choices[m["id"]] = label
        picked = st.selectbox(
            "Answer model", list(choices), format_func=choices.get, key="answer_model",
            help="Automatic uses the first model that is free right now. If you pick one, it is tried first; when "
                 "it is busy or reaches its free limit, the next model answers automatically.",
        )
    chosen_model = None if picked == "auto" else picked
    mode = "auto"  # the retrieval method is chosen per question (see the answer's "Retrieval" line)

    with st.form("ask", clear_on_submit=False, border=False):
        question = st.text_area("Your question", height=90, max_chars=2000,
                                placeholder="e.g. Which dataset was used for evaluation, and what were the results?")
        label = "Ask in this chat" if conv_id else "Ask (starts a new chat)"
        submitted = st.form_submit_button(label, type="primary")

if submitted:
    if not question.strip():
        st.warning("Please enter a question.")
    elif not ready_docs:
        st.warning("No documents in this collection are ready yet.")
    else:
        with st.spinner("Retrieving evidence and drafting an answer…"):
            try:
                result = api.ask(question.strip(), collection, chosen or None, top_k, mode, conversation_id=conv_id,
                                 model=chosen_model)
                st.session_state.conv_id = result["conversation_id"]
                st.session_state.current = result
                st.rerun()  # refresh the chat list and this chat's questions
            except api.ApiError as exc:
                ui.show_api_error(exc)

result = st.session_state.get("current")
if not result:
    st.markdown('<div class="er-note">Tip: ask about methods, datasets, results, limitations, or compare papers. '
                'If the documents do not contain the answer, EvidenceRAG says so instead of guessing. '
                'Earlier chats are listed in the sidebar.</div>', unsafe_allow_html=True)
    st.stop()

if len(messages) > 1:
    with st.expander(f"Questions in this chat ({len(messages)})"):
        for m in messages:
            past = m["result"]
            showing = m["message_id"] == result.get("message_id")
            label, tone = ui.STATUS_LABELS.get(past["status"], (past["status"], "info"))
            cols = st.columns([5, 1.4, 0.8], vertical_alignment="center")
            cols[0].markdown(ui.esc(m["question"]) + (" <span class='er-meta'>· shown below</span>" if showing else ""),
                             unsafe_allow_html=True)
            cols[1].markdown(ui.badge(label, tone), unsafe_allow_html=True)
            if not showing and cols[2].button("Show", key=f"msg-{m['message_id']}"):
                st.session_state.current = {**past, "message_id": m["message_id"]}
                st.rerun()

# ----------------------------------------------------------------------------- answer + evidence

st.divider()
answer_col, evidence_col = st.columns([1.35, 1], gap="large")
labels_in_answer = {label for s in result["sentences"] for label in s["citations"]}

with answer_col:
    label, tone = ui.STATUS_LABELS.get(result["status"], (result["status"], "info"))
    st.markdown(f'<p class="er-eyebrow">Answer</p><p class="er-question">{ui.esc(result["question"])}</p>',
                unsafe_allow_html=True)
    st.markdown(ui.badge(label, tone), unsafe_allow_html=True)
    st.markdown(ui.provenance(result), unsafe_allow_html=True)
    if result["sentences"]:
        parts = []
        for s in result["sentences"]:
            chips = "".join(f'<span class="er-cite">{ui.esc(c)}</span>' for c in s["citations"])
            flag = ""
            if s["verdict"] == "weak":
                why = "number not found in the cited passage" if s["numbers_not_in_evidence"] else "low word overlap with the cited passage"
                flag = f'<span class="er-flag" title="{why}">⚠ weakly supported</span>'
            elif s["verdict"] in ("uncited", "invalid"):
                flag = '<span class="er-flag">⚠ no valid citation</span>'
            parts.append(f'<p class="er-sentence">{ui.esc(s["text"])}{chips}{flag}</p>')
        st.markdown(f'<div class="er-answer">{"".join(parts)}</div>', unsafe_allow_html=True)
    if result.get("message"):
        heading = {"partial": "Not covered by the evidence", "ambiguous": "Clarification needed",
                   "error": "What went wrong"}.get(result["status"], "Why there is no answer")
        st.markdown(f'<div class="er-note"><strong>{heading}:</strong> {ui.esc(result["message"])}</div>',
                    unsafe_allow_html=True)
    if result["status"] == "insufficient_evidence" and result["evidence"]:
        st.caption("The passages on the right were the closest matches; none of them answered the question. "
                   "If you expected an answer, the information may be phrased differently or not retrieved — "
                   "try rephrasing or limiting the search to one document.")
    notes = []
    if result.get("fabricated_citations"):
        notes.append(f"Removed citations to evidence that was never provided: {', '.join(result['fabricated_citations'])}.")
    if result.get("weak_sentences"):
        notes.append(f"{result['weak_sentences']} sentence(s) are only weakly supported by their citations (heuristic check).")
    for note in notes:
        st.markdown(f'<div class="er-note">{ui.esc(note)}</div>', unsafe_allow_html=True)
    gen = result.get("generation") or {}
    latency = result.get("latency_ms", {})
    meta = [f"{len(result['evidence'])} passages from {result['retrieval'].get('searched_documents', 0)} document(s)"]
    if latency.get("total_ms"):
        meta.append(f"{latency['total_ms'] / 1000:.1f} s")
    st.markdown(f'<p class="er-meta">{" · ".join(map(ui.esc, meta))}</p>', unsafe_allow_html=True)
    st.caption("Citations are checked automatically: every cited label must be a passage the model was given, and "
               "numbers must appear in the cited text. This is not proof of correctness — open the source page to verify.")

with evidence_col:
    st.markdown('<p class="er-eyebrow">Evidence</p>', unsafe_allow_html=True)
    st.caption("Ranked passages retrieved for this question. Scores rank passages; they are not probabilities.")
    if not result["evidence"]:
        st.markdown('<div class="er-note">No passages were retrieved.</div>', unsafe_allow_html=True)
    for i, item in enumerate(result["evidence"]):
        chunk = item["chunk"]
        cited = item["cited"]
        label = item.get("label")
        with st.container(border=True):
            chip = f'<span class="er-cite">{ui.esc(label)}</span>' if label else ""
            section = f" · {ui.esc(chunk['section'][:48])}" if chunk.get("section") else ""
            st.markdown(
                f'<div class="er-evidence-head">{chip}{ui.esc(chunk["filename"])} · '
                f'{ui.pages_label(chunk["page_start"], chunk["page_end"])}{section}</div>'
                f'<div class="er-meta">rank {chunk["rank"]} · {chunk["score_type"]} {chunk["score"]:.3f}'
                f'{" · cited in answer" if cited else ""}</div>',
                unsafe_allow_html=True,
            )
            with st.expander("Passage", expanded=cited and label in labels_in_answer and i < 3):
                st.markdown(f'<div class="er-passage">{ui.esc(chunk["text"])}</div>', unsafe_allow_html=True)
            if st.button("View source page", key=f"page-{chunk['chunk_id']}"):
                show_page(chunk["doc_id"], chunk["filename"], chunk["page_start"], chunk["text"])
