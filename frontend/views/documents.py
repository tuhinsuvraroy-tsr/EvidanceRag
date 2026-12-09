"""Documents: upload, processing status, metadata, reprocess and delete."""

from __future__ import annotations

import re

import api_client as api
import streamlit as st
import ui
from doc_table import document_table

ui.header("Your documents", "Upload text-based PDFs. Each file is checked, read page by page and indexed for "
          "questions. Open any of them to read the original.")

COLLECTION_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")


@st.dialog("Document", width="large")
def view_pdf(doc: dict) -> None:
    """The original PDF in an in-app viewer (scroll, zoom), with a download button."""
    head, action = st.columns([3, 1], vertical_alignment="center")
    pages = f" · {doc['page_count']} pages" if doc.get("page_count") else ""
    head.markdown(f'<p class="er-question" style="margin:0">{ui.esc(doc["filename"])}</p>'
                  f'<p class="er-mono-meta">{ui.esc(doc["collection"])}{pages} · '
                  f'{doc["size_bytes"] / 1024:,.0f} KB</p>', unsafe_allow_html=True)
    try:
        data = api.document_file(doc["doc_id"])
    except api.ApiError as exc:
        ui.show_api_error(exc)
        return
    action.download_button("Download", data=data, file_name=doc["filename"], mime="application/pdf",
                           use_container_width=True, icon=":material/download:")
    st.pdf(data, height=720)


@st.dialog("Delete document")
def confirm_delete(doc: dict) -> None:
    st.markdown(f"Delete **{ui.esc(doc['filename'])}**?")
    st.markdown("This permanently removes the original PDF, its extracted text, chunks and search vectors. "
                "It will no longer be used to answer questions. This cannot be undone.")
    left, right = st.columns(2)
    if left.button("Cancel", use_container_width=True):
        st.rerun()
    if right.button(f"Delete {doc['filename'][:28]}", type="primary", use_container_width=True,):
        try:
            api.delete_document(doc["doc_id"])
            st.session_state.flash = f"Deleted {doc['filename']}."
            st.session_state.pop("selected_doc", None)
            # New widget key → the table forgets its row selection (row indexes shift after a delete).
            st.session_state.table_version = st.session_state.get("table_version", 0) + 1
        except api.ApiError as exc:
            st.session_state.flash_error = str(exc)
        st.rerun()


if msg := st.session_state.pop("flash", None):
    st.success(msg, icon=":material/check_circle:")
if msg := st.session_state.pop("flash_error", None):
    st.error(msg, icon=":material/error:")

if api.signed_in_user() is None:
    with st.container(border=True):
        st.markdown("#### Upload")
        st.file_uploader("PDF files (up to 10 at a time, 20 MB each)", type=["pdf"], accept_multiple_files=True)
        if st.button("Upload and process", type="primary"):
            st.session_state.guest_prompt_upload = True
    if st.session_state.get("guest_prompt_upload"):
        ui.sign_in_prompt("upload documents", then="documents", key="upload")
    else:
        st.markdown('<div class="er-note">Uploaded documents are stored in your private account. '
                    "Sign in or create a free account to upload.</div>", unsafe_allow_html=True)
    st.stop()

try:
    existing = api.collections()
    limits = api.system()["config"]["limits"]
except api.ApiError as exc:
    ui.show_api_error(exc)
    st.stop()

# ----------------------------------------------------------------------------- upload

with st.container(border=True):
    st.markdown("#### Upload")
    files = st.file_uploader(
        f"PDF files (up to {limits['max_files_per_request']} at a time, {limits['max_upload_mb']} MB each)",
        type=["pdf"], accept_multiple_files=True,
    )
    c1, c2, c3 = st.columns([1.4, 1.4, 1], vertical_alignment="bottom")
    options = sorted(set(existing) | {"default"})
    target = c1.selectbox("Add to collection", options + ["+ New collection"],
                          index=options.index("default"))
    new_name = c2.text_input("New collection name", placeholder="e.g. thesis-papers",
                             disabled=target != "+ New collection",
                             help="Lowercase letters, digits, '-' and '_'.")
    upload_clicked = c3.button("Upload and process", type="primary", disabled=not files, use_container_width=True,)
    if upload_clicked and files:
        collection = new_name.strip() if target == "+ New collection" else target
        if not COLLECTION_RE.match(collection):
            st.error("Collection names use 1–40 lowercase letters, digits, '-' or '_'.")
        else:
            try:
                response = api.upload([(f.name, f.getvalue()) for f in files], collection)
                accepted = [r for r in response["results"] if r["accepted"]]
                rejected = [r for r in response["results"] if not r["accepted"]]
                if accepted:
                    st.success(f"{len(accepted)} file(s) accepted. Processing runs in the background; "
                               "status updates below.", icon=":material/hourglass_top:")
                for r in rejected:
                    st.error(f"**{r['filename']}** was rejected: {r['error_message']}", icon=":material/block:")
            except api.ApiError as exc:
                ui.show_api_error(exc)

# ----------------------------------------------------------------------------- document list


@st.fragment(run_every=3)
def library() -> None:
    try:
        docs = api.documents()
    except api.ApiError as exc:
        ui.show_api_error(exc)
        return
    busy = [d for d in docs if d["status"] in ("pending", "processing")]
    st.markdown(f"#### Library · {len(docs)} document(s)" + (f" · {len(busy)} processing" if busy else ""))
    if not docs:
        st.markdown('<div class="er-note">No documents yet. Upload a PDF above.</div>', unsafe_allow_html=True)
        return
    rows = [{
        "id": d["doc_id"],
        "name": d["filename"],
        "collection": d["collection"],
        "status": ui.DOC_STATUS.get(d["status"], (d["status"], ""))[0],
        "tone": ui.DOC_STATUS.get(d["status"], (d["status"], "info"))[1],
        "pages": d["page_count"],
        "passages": d["n_chunks"] if d["status"] == "ready" else None,
        "uploaded": d["created_at"][:16].replace("T", " "),
        "notes": (d["error_message"] if d["status"] == "failed"
                  else f"{len(d['warnings'])} warning(s)" if d["warnings"] else ""),
    } for d in docs]
    current = st.session_state.get("selected_doc")
    event = document_table(rows, current, key=f"doc_table_{st.session_state.get('table_version', 0)}")
    if event.open:
        # Double-click / Enter: select the document and open its PDF (the dialog lives outside this fragment).
        st.session_state.selected_doc = event.open
        st.session_state.open_pdf = event.open
        st.rerun(scope="app")
    if event.select and event.select != current:
        # The table lives in an auto-refreshing fragment; the details panel lives outside it,
        # so a selection change needs a full-page rerun to show the details.
        st.session_state.selected_doc = event.select
        st.rerun(scope="app")
    st.caption("Double-click a document to read the PDF. Click once to see its details, reprocess or delete it.")


library()

# ----------------------------------------------------------------------------- details

selected = st.session_state.get("selected_doc")
if selected:
    try:
        doc = next((d for d in api.documents() if d["doc_id"] == selected), None)
    except api.ApiError as exc:
        ui.show_api_error(exc)
        doc = None
    if doc:
        with st.container(border=True):
            label, tone = ui.DOC_STATUS.get(doc["status"], (doc["status"], "info"))
            st.markdown(f"#### {ui.esc(doc['filename'])} {ui.badge(label, tone)}", unsafe_allow_html=True)
            if doc.get("title") and doc["title"] != doc["filename"]:
                st.markdown(f'<p class="er-meta">Title: {ui.esc(doc["title"])}</p>', unsafe_allow_html=True)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Pages", doc["page_count"] or "—")
            m2.metric("Chunks", doc["n_chunks"] or "—")
            m3.metric("Characters", f"{doc['text_chars']:,}" if doc["text_chars"] else "—")
            m4.metric("Size", f"{doc['size_bytes'] / 1024:.0f} KB")
            if doc["status"] == "failed":
                st.error(f"{doc['error_message']} (code: {doc['error_code']})", icon=":material/error:")
            for warning in doc["warnings"]:
                st.markdown(f'<div class="er-note">{ui.esc(warning)}</div>', unsafe_allow_html=True)
            with st.expander("Processing details"):
                st.json({"doc_id": doc["doc_id"], "collection": doc["collection"], "sha256": doc["sha256"],
                         "chunking": doc["chunk_config"], "embedder": doc["embedding_fingerprint"],
                         "timings_ms": doc["timings"], "updated_at": doc["updated_at"]})
            a0, a1, a2, _ = st.columns([1.1, 1, 1, 2])
            if a0.button("Open PDF", type="primary", use_container_width=True, icon=":material/picture_as_pdf:",
                         disabled=doc["status"] == "deleting"):
                view_pdf(doc)
            elif st.session_state.pop("open_pdf", None) == doc["doc_id"] and doc["status"] != "deleting":
                view_pdf(doc)  # opened by double-clicking the row
            if a1.button("Reprocess", use_container_width=True,
                         disabled=doc["status"] in ("pending", "processing", "deleting")):
                try:
                    api.reprocess(doc["doc_id"])
                    st.session_state.flash = f"Reprocessing {doc['filename']}…"
                    st.rerun()
                except api.ApiError as exc:
                    ui.show_api_error(exc)
            if a2.button("Delete…", use_container_width=True,
                         disabled=doc["status"] == "deleting"):
                confirm_delete(doc)
