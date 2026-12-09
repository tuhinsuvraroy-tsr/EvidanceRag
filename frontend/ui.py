"""Design system for the Streamlit UI: tokens, stylesheet, brand mark, opening animation and shared helpers.

Palette "Candy on black" (near-black ground, teal accent) with Geist / Geist Mono. One button pair, one card
style, one radius scale; motion is limited to a single opening sequence, hover/press feedback and the hero's
entrance. Everything rests under ``prefers-reduced-motion``.
"""

from __future__ import annotations

import html

import streamlit as st

FONTS = ("https://fonts.googleapis.com/css2?family=Geist:wght@400..700"
         "&family=Geist+Mono:wght@400..500&display=swap")

CSS = """
<style>
@import url('__FONTS__');
:root {
  --er-bg: #000000; --er-surface: #0d0d0d; --er-raised: #131313; --er-line: #1e1e1e; --er-line-hi: #2c2c2c;
  --er-ink: #f4f4f2; --er-muted: #9a9a96; --er-faint: #6b6b68;
  --er-accent: #93f1f7; --er-accent-ink: #001a1c; --er-accent-soft: rgba(147, 241, 247, 0.10);
  --er-accent-line: rgba(147, 241, 247, 0.32);
  --er-ok: #9ae187; --er-warn: #f2c76e; --er-bad: #ff8f86; --er-info: #a9bccd;
  --er-mono: 'Geist Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
  --er-ease: cubic-bezier(.2, .7, .2, 1);
}

/* ---------- canvas and type (Streamlit's own elements) ---------- */
.block-container { max-width: 1200px; padding-top: 2.4rem; padding-bottom: 5rem; }
[data-testid="stHeader"] { background: rgba(0, 0, 0, 0.72); backdrop-filter: blur(10px); }
h1, h2, h3, h4, h5 { letter-spacing: -0.03em !important; color: var(--er-ink); }
h1 { font-size: 2.1rem !important; line-height: 1.12 !important; }
h2 { font-size: 1.45rem !important; }
h3 { font-size: 1.12rem !important; letter-spacing: -0.02em !important; }
p, li, label { line-height: 1.6; }
a { text-decoration-thickness: 1px; text-underline-offset: 3px; }
::selection { background: rgba(147, 241, 247, 0.28); }

/* ---------- buttons: step on hover, press on click ---------- */
[data-testid^="stBaseButton-"] { transition: transform .16s var(--er-ease), background-color .16s, border-color .16s,
  box-shadow .16s; font-weight: 500; letter-spacing: -0.005em; }
[data-testid^="stBaseButton-"]:hover:not(:disabled) { transform: translateY(-1px); }
[data-testid^="stBaseButton-"]:active:not(:disabled) { transform: translateY(0) scale(0.985); }
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {
  color: var(--er-accent-ink) !important; background: var(--er-accent) !important; border-color: var(--er-accent) !important; }
[data-testid="stBaseButton-primary"]:hover:not(:disabled),
[data-testid="stBaseButton-primaryFormSubmit"]:hover:not(:disabled) { box-shadow: 0 6px 22px -8px rgba(147, 241, 247, 0.55); }
[data-testid="stBaseButton-primary"] p, [data-testid="stBaseButton-primaryFormSubmit"] p,
[data-testid="stBaseButton-primary"] span { color: var(--er-accent-ink) !important; }
[data-testid^="stBaseButton-"]:disabled { opacity: 0.38; cursor: not-allowed; box-shadow: none !important; }
[data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-secondaryFormSubmit"] {
  background: var(--er-surface); border-color: var(--er-line-hi); }
[data-testid="stBaseButton-secondary"]:hover:not(:disabled) { border-color: var(--er-accent-line); color: var(--er-ink); }
[data-testid="stBaseButton-tertiary"] { justify-content: flex-start; color: var(--er-muted); }
[data-testid="stBaseButton-tertiary"]:hover:not(:disabled) { color: var(--er-ink); transform: none; }

/* ---------- cards (bordered containers, forms, expanders), metrics, sidebar nav ---------- */
[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stForm"], [data-testid="stExpander"] details {
  background: var(--er-surface); border-color: var(--er-line) !important; transition: border-color .2s; }
[data-testid="stVerticalBlockBorderWrapper"]:hover { border-color: var(--er-line-hi) !important; }
[data-testid="stForm"] { padding: 1.2rem 1.25rem; }
[data-testid="stMetricValue"] { font-family: var(--er-mono); font-weight: 500; letter-spacing: -0.02em; }
[data-testid="stMetricLabel"] p { color: var(--er-muted); font-size: 0.8rem; }
[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] { border-radius: 8px; transition: background-color .15s; }
[data-testid="stSidebar"] [data-testid="stSidebarNavLink"][aria-current="page"] { background: var(--er-accent-soft); }
[data-testid="stSidebar"] [data-testid="stSidebarNavLink"][aria-current="page"] span { color: var(--er-accent); }

/* ---------- components: nested so they outrank Streamlit's own paragraph rules ---------- */
[data-testid="stMarkdownContainer"] {
  .er-mono { font-family: var(--er-mono); }
  .er-eyebrow { font-family: var(--er-mono); font-size: 0.72rem; letter-spacing: 0.14em; text-transform: uppercase;
    color: var(--er-accent); margin: 0 0 0.6rem 0; display: flex; align-items: center; gap: 0.5rem; }
  .er-eyebrow::before { content: ""; width: 18px; height: 1px; background: var(--er-accent); opacity: 0.7; }
  .er-subtitle { color: var(--er-muted); margin: -0.4rem 0 1.6rem 0; max-width: 720px; font-size: 1rem; }
  .er-meta { color: var(--er-muted); font-size: 0.86rem; margin: 0; }
  .er-mono-meta { font-family: var(--er-mono); color: var(--er-faint); font-size: 0.74rem; letter-spacing: 0.02em; margin: 0; }

  /* sidebar brand and account */
  .er-brand { display: flex; align-items: center; gap: 0.6rem; margin: 0.2rem 0 0.4rem 0; }
  .er-brand-name { font-weight: 600; letter-spacing: -0.03em; font-size: 1.08rem; color: var(--er-ink); }
  .er-brand-name span { color: var(--er-accent); }
  .er-side-label { font-family: var(--er-mono); font-size: 0.68rem; letter-spacing: 0.14em; text-transform: uppercase;
    color: var(--er-faint); margin: 1rem 0 0.35rem 0; }
  .er-user { display: flex; align-items: center; gap: 0.6rem; margin-bottom: 0.3rem; }
  .er-avatar { width: 30px; height: 30px; border-radius: 999px; background: var(--er-accent-soft); color: var(--er-accent);
    border: 1px solid var(--er-accent-line); display: inline-flex; align-items: center; justify-content: center;
    font-family: var(--er-mono); font-size: 0.8rem; font-weight: 500; flex: none; }
  .er-user-name { font-size: 0.9rem; color: var(--er-ink); line-height: 1.25; }
  .er-user-mail { font-size: 0.74rem; color: var(--er-faint); font-family: var(--er-mono); overflow: hidden;
    text-overflow: ellipsis; white-space: nowrap; max-width: 180px; }

  /* status badges and citation chips */
  .er-badge { display: inline-flex; align-items: center; gap: 0.4rem; padding: 0.16rem 0.6rem; border-radius: 999px;
    font-size: 0.74rem; font-weight: 500; border: 1px solid transparent; white-space: nowrap; font-family: var(--er-mono); }
  .er-badge::before { content: ""; width: 6px; height: 6px; border-radius: 999px; background: currentColor; }
  .er-badge.ok   { color: var(--er-ok);   background: rgba(154, 225, 135, 0.09); border-color: rgba(154, 225, 135, 0.28); }
  .er-badge.warn { color: var(--er-warn); background: rgba(242, 199, 110, 0.09); border-color: rgba(242, 199, 110, 0.28); }
  .er-badge.bad  { color: var(--er-bad);  background: rgba(255, 143, 134, 0.09); border-color: rgba(255, 143, 134, 0.28); }
  .er-badge.info { color: var(--er-info); background: rgba(169, 188, 205, 0.08); border-color: rgba(169, 188, 205, 0.25); }
  .er-cite { display: inline-block; margin-left: 0.3rem; padding: 0 0.4rem; border-radius: 5px; background: var(--er-accent-soft);
    color: var(--er-accent); border: 1px solid var(--er-accent-line); font-size: 0.7rem; font-weight: 500; line-height: 1.5;
    font-family: var(--er-mono); vertical-align: 1px; transition: background-color .15s, box-shadow .15s; }
  .er-cite:hover { background: rgba(147, 241, 247, 0.2); box-shadow: 0 0 0 3px rgba(147, 241, 247, 0.08); }
  .er-flag { color: var(--er-warn); font-size: 0.8rem; margin-left: 0.35rem; font-family: var(--er-mono); }

  /* answer provenance: model, retrieval method, depth */
  .er-prov { display: flex; flex-wrap: wrap; gap: 0.4rem; margin: 0.75rem 0 0.35rem 0; }
  .er-prov-item { display: inline-flex; align-items: center; gap: 0.45rem; padding: 0.22rem 0.6rem; border-radius: 8px;
    border: 1px solid var(--er-line-hi); background: var(--er-surface); font-size: 0.78rem; color: var(--er-ink); }
  .er-prov-k { font-family: var(--er-mono); font-size: 0.64rem; letter-spacing: 0.1em; text-transform: uppercase;
    color: var(--er-faint); }
  .er-prov-note { font-size: 0.8rem; color: var(--er-muted); margin: 0.1rem 0 0.9rem 0; }

  /* answer and evidence */
  .er-answer { background: var(--er-surface); border: 1px solid var(--er-line); border-radius: 12px; padding: 1.2rem 1.35rem; }
  .er-sentence { margin: 0 0 0.6rem 0; color: var(--er-ink); font-size: 1rem; line-height: 1.7; }
  .er-sentence:last-child { margin-bottom: 0; }
  .er-evidence-head { font-size: 0.86rem; color: var(--er-ink); font-weight: 500; display: flex; align-items: center;
    gap: 0.2rem; flex-wrap: wrap; }
  .er-evidence-head .er-cite { margin-left: 0; margin-right: 0.4rem; }
  .er-passage { font-size: 0.9rem; line-height: 1.65; color: #d7d7d3; white-space: pre-wrap; }
  .er-note { border-left: 2px solid var(--er-line-hi); padding: 0.45rem 0.9rem; color: var(--er-muted);
    font-size: 0.88rem; margin: 0.7rem 0; }
  .er-question { font-size: 1.3rem; font-weight: 500; letter-spacing: -0.025em; color: var(--er-ink); margin: 0 0 0.6rem 0;
    line-height: 1.3; }

  /* home: hero */
  h1.er-hero-title { font-size: clamp(2.3rem, 4.2vw, 3.5rem) !important; line-height: 1.04 !important;
    letter-spacing: -0.045em !important; font-weight: 500; color: var(--er-ink); margin: 0 0 1.1rem 0; padding: 0; }
  .er-hero-title em { font-style: normal; color: var(--er-accent); }
  .er-lead { font-size: 1.08rem; line-height: 1.6; color: var(--er-muted); max-width: 540px; margin: 0 0 1.4rem 0; }
  .er-fact { font-family: var(--er-mono); font-size: 0.76rem; color: var(--er-faint); margin: 1rem 0 0 0; }
  .er-fact b { color: var(--er-ink); font-weight: 500; }
  [data-enter] { animation: er-enter .8s var(--er-ease) both; }
  [data-enter="2"] { animation-delay: .12s; }
  [data-enter="3"] { animation-delay: .24s; }

  /* home: the answer view as a product frame */
  .er-frame { border: 1px solid var(--er-line-hi); border-radius: 14px; background: var(--er-surface); overflow: hidden;
    box-shadow: 0 40px 80px -40px rgba(147, 241, 247, 0.18); }
  .er-frame-bar { display: flex; align-items: center; gap: 0.45rem; padding: 0.6rem 0.85rem;
    border-bottom: 1px solid var(--er-line); background: #090909; }
  .er-frame-dot { width: 8px; height: 8px; border-radius: 999px; background: #262626; }
  .er-frame-title { font-family: var(--er-mono); font-size: 0.7rem; color: var(--er-faint); margin-left: 0.4rem; }
  .er-frame-body { display: grid; grid-template-columns: 1.2fr 1fr; }
  .er-frame-main { padding: 1.05rem 1.15rem; border-right: 1px solid var(--er-line); }
  .er-frame-side { padding: 1rem; background: #0a0a0a; }
  .er-frame-q { font-size: 0.95rem; color: var(--er-ink); font-weight: 500; margin: 0 0 0.6rem 0; letter-spacing: -0.01em;
    line-height: 1.4; }
  .er-frame-s { font-size: 0.84rem; color: #d9d9d5; line-height: 1.6; margin: 0.6rem 0 0 0; }
  .er-frame-ev { border: 1px solid var(--er-line); border-radius: 9px; padding: 0.6rem 0.7rem; margin-bottom: 0.55rem;
    font-size: 0.76rem; color: var(--er-muted); line-height: 1.5; background: var(--er-surface); }
  .er-frame-ev:last-child { margin-bottom: 0; }
  .er-frame-ev.cited { border-color: var(--er-accent-line); }
  .er-frame-ev .er-cite { margin: 0 0.4rem 0 0; }
  .er-frame-src { font-family: var(--er-mono); font-size: 0.66rem; color: var(--er-faint); margin-bottom: 0.35rem; }
  .er-mark { background: linear-gradient(transparent 58%, rgba(147, 241, 247, 0.3) 58%); color: var(--er-ink);
    background-size: 0% 100%; background-repeat: no-repeat; animation: er-mark 3.2s var(--er-ease) .9s infinite; }
  .er-frame-check { display: flex; gap: 0.45rem; flex-wrap: wrap; margin-top: 0.9rem; }
  .er-frame-check span { font-family: var(--er-mono); font-size: 0.66rem; color: var(--er-ok);
    border: 1px solid rgba(154, 225, 135, 0.25); border-radius: 6px; padding: 0.1rem 0.45rem; }

  /* home: pipeline and pillars */
  .er-section-title { font-size: 1.6rem; font-weight: 500; letter-spacing: -0.035em; color: var(--er-ink); margin: 0 0 0.4rem 0; }
  .er-pipe { display: grid; grid-template-columns: repeat(5, 1fr); position: relative; margin: 1.8rem 0 0.4rem 0; }
  .er-pipe::before { content: ""; position: absolute; left: 10%; right: 10%; top: 21px; height: 1px; background: var(--er-line-hi); }
  .er-pipe::after { content: ""; position: absolute; top: 18px; left: 10%; width: 7px; height: 7px; border-radius: 999px;
    background: var(--er-accent); box-shadow: 0 0 12px var(--er-accent); animation: er-pulse 3.6s linear infinite; }
  .er-pipe-step { text-align: center; padding: 0 0.6rem; position: relative; }
  .er-pipe-node { width: 42px; height: 42px; margin: 0 auto 0.8rem auto; border-radius: 12px; border: 1px solid var(--er-line-hi);
    background: var(--er-surface); display: flex; align-items: center; justify-content: center; font-family: var(--er-mono);
    font-size: 0.76rem; color: var(--er-accent); position: relative; z-index: 1; }
  .er-pipe-step:last-child .er-pipe-node { border-color: var(--er-accent-line); background: #06191a; }
  .er-pipe-name { font-size: 0.95rem; color: var(--er-ink); font-weight: 500; margin: 0 0 0.25rem 0; }
  .er-pipe-text { font-size: 0.82rem; color: var(--er-muted); line-height: 1.5; margin: 0; }
  .er-pillar { border-top: 1px solid var(--er-line-hi); padding-top: 1rem; }
  .er-pillar-n { font-family: var(--er-mono); font-size: 0.72rem; color: var(--er-accent); margin: 0 0 0.6rem 0; }
  .er-pillar-t { font-size: 1.08rem; font-weight: 500; letter-spacing: -0.02em; color: var(--er-ink); margin: 0 0 0.35rem 0; }
  .er-pillar-p { font-size: 0.9rem; color: var(--er-muted); line-height: 1.6; margin: 0; }

  /* account page */
  .er-or { display: flex; align-items: center; gap: 0.8rem; margin: 0.9rem 0 0.9rem 0; color: var(--er-faint);
    font-family: var(--er-mono); font-size: 0.7rem; letter-spacing: 0.12em; text-transform: uppercase; }
  .er-or::before, .er-or::after { content: ""; flex: 1; height: 1px; background: var(--er-line); }
  .er-auth-panel { border: 1px solid var(--er-line); border-radius: 14px; padding: 1.8rem 1.6rem;
    background: radial-gradient(120% 80% at 0% 0%, rgba(147, 241, 247, 0.10), transparent 60%), var(--er-surface); }
  .er-auth-title { font-size: 1.75rem; font-weight: 500; line-height: 1.15; letter-spacing: -0.035em; color: var(--er-ink);
    margin: 0.4rem 0 0.8rem 0; }
  .er-auth-list { list-style: none; padding: 0; margin: 1.2rem 0 0 0; }
  .er-auth-list li { font-size: 0.88rem; color: var(--er-muted); padding: 0.6rem 0; margin: 0; border-top: 1px solid var(--er-line);
    display: flex; gap: 0.7rem; }
  .er-auth-list li b { font-family: var(--er-mono); color: var(--er-accent); font-weight: 500; font-size: 0.75rem; padding-top: 0.15rem; }

  /* opening animation (once per visit) */
  .er-intro { position: fixed; inset: 0; z-index: 999999; background: var(--er-bg); display: flex; align-items: center;
    justify-content: center; flex-direction: column; gap: 1.1rem; pointer-events: none;
    animation: er-intro-out .6s var(--er-ease) 1.9s forwards; }
  .er-intro .er-doc { stroke-dasharray: 220; stroke-dashoffset: 220; animation: er-draw .9s var(--er-ease) .1s forwards; }
  .er-intro .er-line { stroke-dasharray: 40; stroke-dashoffset: 40; animation: er-draw .45s var(--er-ease) forwards; }
  .er-intro .er-line.l1 { animation-delay: .55s; }
  .er-intro .er-line.l2 { animation-delay: .7s; }
  .er-intro .er-tick { stroke-dasharray: 40; stroke-dashoffset: 40; animation: er-draw .45s var(--er-ease) 1s forwards; }
  .er-intro-name { font-size: 1.6rem; font-weight: 500; letter-spacing: -0.04em; color: var(--er-ink); opacity: 0;
    animation: er-rise .6s var(--er-ease) 1.05s forwards; }
  .er-intro-name span { color: var(--er-accent); }
  .er-intro-tag { font-family: var(--er-mono); font-size: 0.72rem; letter-spacing: 0.16em; text-transform: uppercase;
    color: var(--er-faint); opacity: 0; animation: er-rise .6s var(--er-ease) 1.25s forwards; }
  .er-intro-bar { width: 120px; height: 1px; background: var(--er-line-hi); overflow: hidden; }
  .er-intro-bar::after { content: ""; display: block; height: 100%; width: 100%; background: var(--er-accent);
    transform: translateX(-100%); animation: er-load 1.7s var(--er-ease) .1s forwards; }

  @media (max-width: 760px) {
    .er-frame-body { grid-template-columns: 1fr; }
    .er-frame-main { border-right: 0; border-bottom: 1px solid var(--er-line); }
    .er-pipe { grid-template-columns: 1fr; gap: 1rem; }
    .er-pipe::before, .er-pipe::after { display: none; }
    .er-pipe-step { display: grid; grid-template-columns: 42px 1fr; column-gap: 0.9rem; row-gap: 0.1rem; text-align: left;
      align-items: start; }
    .er-pipe-node { margin: 0; grid-row: 1 / span 2; }
    .er-pipe-name, .er-pipe-text { grid-column: 2; }
  }
  @media (prefers-reduced-motion: reduce) {
    .er-intro { display: none; }
    .er-mark { background-size: 100% 100%; }
  }
}

@keyframes er-enter { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
@keyframes er-mark { 0% { background-size: 0% 100%; } 30%, 85% { background-size: 100% 100%; } 100% { background-size: 100% 100%; } }
@keyframes er-pulse { from { left: 10%; opacity: 0; } 8% { opacity: 1; } 92% { opacity: 1; } to { left: 90%; opacity: 0; } }
@keyframes er-draw { to { stroke-dashoffset: 0; } }
@keyframes er-rise { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }
@keyframes er-load { to { transform: none; } }
@keyframes er-intro-out { to { opacity: 0; visibility: hidden; transform: scale(1.02); } }

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation-duration: 0.001ms !important; animation-delay: 0s !important;
    animation-iteration-count: 1 !important; transition: none !important; }
}
</style>
""".replace("__FONTS__", FONTS)

# A page outline with two text lines and a check: "the answer, with its evidence".
BRAND_MARK = """<svg width="{size}" height="{size}" viewBox="0 0 40 40" fill="none" aria-hidden="true">
<path class="er-doc" d="M11 5.5h12.5L31 13v21.5H11z" stroke="#93f1f7" stroke-width="2" stroke-linejoin="round"/>
<path class="er-doc" d="M23.5 5.5V13H31" stroke="#93f1f7" stroke-width="2" stroke-linejoin="round"/>
<path class="er-line l1" d="M15.5 18.5h11" stroke="#f4f4f2" stroke-width="2" stroke-linecap="round" opacity=".55"/>
<path class="er-line l2" d="M15.5 23.5h7" stroke="#f4f4f2" stroke-width="2" stroke-linecap="round" opacity=".55"/>
<path class="er-tick" d="M19.5 29.5l3 3 6-6.5" stroke="#9ae187" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
</svg>"""

DEPTH_PASSAGES = {"Low": 4, "Medium": 6, "High": 10}  # "Answer depth" → passages given to the model
METHOD_LABELS = {
    "dense": "Semantic",
    "hybrid": "Hybrid (meaning + keywords)",
    "bm25": "Keyword (BM25)",
}

STATUS_LABELS = {
    "answered": ("Answered from evidence", "ok"),
    "partial": ("Partially answered", "warn"),
    "insufficient_evidence": ("Insufficient evidence", "info"),
    "ambiguous": ("Needs clarification", "warn"),
    "error": ("Could not answer", "bad"),
}
DOC_STATUS = {
    "ready": ("Ready", "ok"),
    "processing": ("Processing", "info"),
    "pending": ("Queued", "info"),
    "failed": ("Failed", "bad"),
    "deleting": ("Deleting", "warn"),
}


def apply_style() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def brand_mark(size: int = 28) -> str:
    return BRAND_MARK.format(size=size)


def opening_animation() -> None:
    """Brand sequence shown once per browser session (skipped under reduced motion)."""
    if st.session_state.get("intro_shown"):
        return
    st.session_state.intro_shown = True
    st.markdown(
        f'<div class="er-intro" aria-hidden="true">{brand_mark(76)}'
        '<div class="er-intro-name">Evidence<span>RAG</span></div>'
        '<div class="er-intro-tag">Answers you can check</div><div class="er-intro-bar"></div></div>',
        unsafe_allow_html=True,
    )


def model_label(model_id: str | None) -> str:
    """'gemini-3.5-flash-lite' → 'Gemini 3.5 Flash Lite'."""
    if not model_id:
        return "—"
    if model_id.startswith("mock"):
        return "Offline test model"
    return " ".join(part.capitalize() if not part[:1].isdigit() else part for part in model_id.split("-"))


def provenance(result: dict) -> str:
    """One line under an answer: which model answered, how passages were found, and the answer depth."""
    retrieval = result.get("retrieval") or {}
    gen = result.get("generation") or {}
    items = []
    if gen.get("model"):
        model = model_label(gen["model"])
        version = gen.get("model_version")
        title = f' title="served as {esc(version)}"' if version and version != gen["model"] else ""
        items.append(f'<span class="er-prov-item"{title}><span class="er-prov-k">Answered by</span>{esc(model)}</span>')
    else:
        items.append('<span class="er-prov-item"><span class="er-prov-k">Answered by</span>no model call</span>')
    method = METHOD_LABELS.get(retrieval.get("mode", ""), retrieval.get("mode") or "—")
    chosen = " · auto" if retrieval.get("mode_requested") == "auto" else ""
    items.append(f'<span class="er-prov-item"><span class="er-prov-k">Retrieval</span>{esc(method)}{chosen}</span>')
    top_k = retrieval.get("top_k")
    depth = next((name for name, k in DEPTH_PASSAGES.items() if k == top_k), None)
    if top_k:
        items.append(f'<span class="er-prov-item"><span class="er-prov-k">Depth</span>'
                     f'{esc(depth + " · " if depth else "")}{top_k} passages</span>')
    notes = []
    if retrieval.get("mode_reason"):
        notes.append(esc(retrieval["mode_reason"]))
    if gen.get("fallback_used") and gen.get("primary_model"):
        notes.append(f"{esc(model_label(gen['primary_model']))} was at its usage limit, so the backup model answered.")
    note = f'<p class="er-prov-note">{" ".join(notes)}</p>' if notes else ""
    return f'<div class="er-prov">{"".join(items)}</div>{note}'


def badge(text: str, tone: str) -> str:
    return f'<span class="er-badge {tone}">{html.escape(text)}</span>'


def esc(text: str | None) -> str:
    return html.escape(text or "")


def pages_label(start: int, end: int) -> str:
    return f"p. {start}" if start == end else f"pp. {start}–{end}"


def header(title: str, subtitle: str, eyebrow: str | None = None) -> None:
    if eyebrow:
        st.markdown(f'<p class="er-eyebrow">{esc(eyebrow)}</p>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<p class="er-subtitle">{esc(subtitle)}</p>', unsafe_allow_html=True)


def show_api_error(exc: Exception) -> None:
    st.error(str(exc), icon=":material/error:")


def go_to_account(mode: str, then: str) -> None:
    """Open the sign-in page in ``mode`` ("Sign in" / "Create account"); return to page ``then`` afterwards."""
    st.session_state.auth_mode = mode
    st.session_state.after_sign_in = then
    st.switch_page("views/account.py")


def sign_in_prompt(action: str, then: str, key: str) -> None:
    """Tell a guest that ``action`` needs an account, with buttons to sign in or sign up."""
    with st.container(border=True):
        st.markdown(f"**Sign in or create an account to {esc(action)}.**")
        st.caption("Your documents and chats are kept in your account, visible only to you, and still there next "
                   "time you sign in.")
        left, right, _ = st.columns([1, 1, 2])
        if left.button("Create account", type="primary", use_container_width=True, key=f"{key}-signup"):
            go_to_account("Create account", then)
        if right.button("Sign in", use_container_width=True, key=f"{key}-signin"):
            go_to_account("Sign in", then)
