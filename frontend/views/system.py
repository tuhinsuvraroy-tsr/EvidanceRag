"""System & privacy: configuration, where data goes, consistency status."""

from __future__ import annotations

import api_client as api
import streamlit as st
import ui

ui.header("System and privacy", "What this deployment runs, where your data goes, and whether the stores are consistent. "
          "Counts below are for your account only.", eyebrow="System")

try:
    info = api.system()
except api.ApiError as exc:
    ui.show_api_error(exc)
    st.stop()

counts = info["counts"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Documents", counts["documents"])
c2.metric("Ready pages", counts["pages"])
c3.metric("Indexed chunks", counts["chunks"])
c4.metric("Collections", counts["collections"])

st.markdown("#### Where your data goes")
for flow in info["config"]["external_data_flows"]:
    st.markdown(f"- {ui.esc(flow)}")
st.markdown("- Your browser loads the interface fonts (Geist) from Google Fonts")
if info["config"]["accounts"].get("google_sign_in"):
    st.markdown("- With Continue with Google: your browser talks to Google directly; this app keeps only your "
                "e-mail address and Google account id")
st.markdown('<div class="er-note">Documents are treated as untrusted input. Text inside documents is never followed '
            "as instructions, but prompt injection cannot be ruled out entirely. Do not upload confidential documents "
            "to a public demo deployment.</div>", unsafe_allow_html=True)

left, right = st.columns(2, gap="large")
with left:
    st.markdown("#### Models")
    emb = info["embedder"]
    st.markdown(f"- Embeddings: **{ui.esc(emb['model'])}**, {emb['dim']} dimensions "
                f"({ui.esc(emb['document_task'])} / {ui.esc(emb['query_task'])})")
    st.markdown(f"- Answers: **{ui.esc(info['llm']['model'])}** via {ui.esc(info['llm']['provider'])}")
    cfg = info["config"]
    st.markdown(f"- Chunking: {cfg['chunking']['strategy']}, {cfg['chunking']['size_tokens']} tokens, "
                f"overlap {cfg['chunking']['overlap_tokens']}")
    st.markdown(f"- Retrieval: {cfg['retrieval']['mode']}, top-{cfg['retrieval']['top_k']}; evidence threshold "
                f"{cfg['retrieval']['min_evidence_score'] if cfg['retrieval']['min_evidence_score'] is not None else 'off (uncalibrated)'}")
with right:
    st.markdown("#### Storage consistency")
    report = info.get("consistency")
    if report:
        tone = "ok" if report["consistent"] else "warn"
        label = "Consistent" if report["consistent"] else "Repaired at last check"
        st.markdown(f"{ui.badge(label, tone)} <span class='er-meta'>checked {ui.esc(report['checked_at'])}</span>",
                    unsafe_allow_html=True)
        st.json({k: v for k, v in report.items() if k not in ("consistent", "checked_at")}, expanded=False)
    if st.button("Run consistency check"):
        with st.spinner("Comparing Postgres records with the vector index…"):
            try:
                st.json(api.reconcile())
            except api.ApiError as exc:
                ui.show_api_error(exc)

with st.expander("Full configuration (no secrets)"):
    st.json(info["config"])
st.caption(f"EvidenceRAG {info['version']}")
