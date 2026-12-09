"""Design system for the Streamlit UI: tokens, stylesheet, brand mark, opening animation and shared helpers.

Light and minimal by default; dark mode is a second token set (``html[data-er-theme="dark"]``, set by
``theme_toggle.py``) matching Streamlit's ``[theme.dark]`` palette in ``.streamlit/config.toml``.

Principles (from readability and minimalism guidance; see DECISIONS.md D-023):
* Body text 16-17px, line height 1.6-1.75, prose capped near 70 characters per line.
* Every text colour passes WCAG AA (4.5:1) in both themes; one accent colour on an otherwise neutral palette.
* Three type levels (page title, section heading, body) in one family (Inter); no decorative uppercase labels.
* Whitespace instead of boxes and dividers; borders only where they group things; no glows or gradients.
* Controls still look clickable; focus is always visible; motion is short and switched off under reduced motion.
"""

from __future__ import annotations

import html

import streamlit as st

FONTS = "https://fonts.googleapis.com/css2?family=Inter:wght@400..700&family=JetBrains+Mono:wght@400..500&display=swap"

CSS = """
<style>
@import url('__FONTS__');
:root {
  --er-bg: #ffffff; --er-surface: #fafaf9; --er-raised: #f6f5f3; --er-line: #e7e5e4; --er-line-hi: #d6d3d1;
  --er-ink: #1c1917; --er-muted: #57534e; --er-faint: #6f6a65;
  --er-accent: #0f6b63; --er-accent-ink: #ffffff; --er-accent-soft: #eef7f5; --er-accent-line: #b9ddd7;
  --er-ok: #15703a; --er-ok-soft: #effaf2; --er-warn: #8a5300; --er-warn-soft: #fdf6e7;
  --er-bad: #b42318; --er-bad-soft: #fdf0ef; --er-info: #475467; --er-info-soft: #f3f4f6;
  --er-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
  --er-shadow: 0 1px 2px rgba(28, 25, 23, 0.04), 0 8px 24px -12px rgba(28, 25, 23, 0.12);
  --er-ease: cubic-bezier(.2, .7, .2, 1);
}
html[data-er-theme="dark"] {
  --er-bg: #131312; --er-surface: #1b1b19; --er-raised: #232321; --er-line: #2c2c2a; --er-line-hi: #3a3a37;
  --er-ink: #e9e7e4; --er-muted: #b3aea8; --er-faint: #99938c;
  --er-accent: #7fc8bd; --er-accent-ink: #131312; --er-accent-soft: rgba(127, 200, 189, 0.12);
  --er-accent-line: rgba(127, 200, 189, 0.35);
  --er-ok: #8fd19e; --er-ok-soft: rgba(143, 209, 158, 0.12); --er-warn: #e9c07a; --er-warn-soft: rgba(233, 192, 122, 0.12);
  --er-bad: #f4a29a; --er-bad-soft: rgba(244, 162, 154, 0.12); --er-info: #b5c0cd; --er-info-soft: rgba(181, 192, 205, 0.10);
  --er-shadow: 0 1px 2px rgba(0, 0, 0, 0.3), 0 8px 24px -12px rgba(0, 0, 0, 0.5);
}

/* ---------- canvas and type (Streamlit's own elements) ---------- */
.block-container { max-width: 1120px; padding-top: 2.6rem; padding-bottom: 5rem; }
h1 { font-size: 2rem !important; line-height: 1.2 !important; letter-spacing: -0.022em !important; font-weight: 600 !important; }
h2 { font-size: 1.4rem !important; letter-spacing: -0.015em !important; }
h3 { font-size: 1.12rem !important; letter-spacing: -0.01em !important; }
p, li { line-height: 1.65; }
a { text-underline-offset: 3px; }
::selection { background: var(--er-accent-soft); }
:focus-visible { outline: 2px solid var(--er-accent) !important; outline-offset: 2px; }

/* ---------- buttons: clear affordance, quiet motion ---------- */
[data-testid^="stBaseButton-"] { transition: background-color .15s, border-color .15s, transform .1s; font-weight: 500; }
[data-testid^="stBaseButton-"]:active:not(:disabled) { transform: scale(0.985); }
[data-testid^="stBaseButton-"]:disabled { opacity: 0.45; cursor: not-allowed; }
/* Primary buttons: white text on the light theme's deep teal, near-black text on the dark theme's light teal. */
[data-testid="stBaseButton-primary"] *, [data-testid="stBaseButton-primaryFormSubmit"] * { color: var(--er-accent-ink) !important; }
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] { color: var(--er-accent-ink) !important; }
[data-testid="stBaseButton-tertiary"] { justify-content: flex-start; color: var(--er-muted); }
[data-testid="stBaseButton-tertiary"]:hover:not(:disabled) { color: var(--er-ink); }

/* ---------- cards: thin borders, no fill changes ---------- */
[data-testid="stVerticalBlockBorderWrapper"] { border-color: var(--er-line) !important; border-radius: 10px; }
[data-testid="stForm"] { border-color: var(--er-line) !important; padding: 1.25rem 1.3rem; }
[data-testid="stMetricValue"] { font-weight: 600; letter-spacing: -0.02em; font-variant-numeric: tabular-nums; }
[data-testid="stMetricLabel"] p { color: var(--er-muted); font-size: 0.82rem; }
[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] { border-radius: 6px; }
[data-testid="stSidebarNavLink"][aria-current="page"] span { color: var(--er-ink); font-weight: 600; }

/* ---------- components (nested so they outrank Streamlit's own paragraph rules) ---------- */
[data-testid="stMarkdownContainer"] {
  .er-mono { font-family: var(--er-mono); }
  .er-eyebrow { font-size: 0.8125rem; font-weight: 600; color: var(--er-accent); margin: 0 0 0.35rem 0; letter-spacing: 0; }
  .er-subtitle { color: var(--er-muted); margin: -0.3rem 0 1.8rem 0; max-width: 62ch; font-size: 1.0625rem; line-height: 1.6; }
  .er-meta { color: var(--er-muted); font-size: 0.875rem; margin: 0; }
  .er-mono-meta { color: var(--er-faint); font-size: 0.8125rem; margin: 0; font-variant-numeric: tabular-nums; }

  /* sidebar */
  .er-brand { display: flex; align-items: center; gap: 0.55rem; margin: 0.1rem 0 0.3rem 0; }
  .er-brand-name { font-weight: 650; letter-spacing: -0.02em; font-size: 1.05rem; color: var(--er-ink); }
  .er-brand-name span { color: var(--er-accent); }
  .er-side-label { font-size: 0.75rem; font-weight: 600; color: var(--er-faint); margin: 1.1rem 0 0.4rem 0; }
  .er-user { display: flex; align-items: center; gap: 0.6rem; margin-bottom: 0.4rem; }
  .er-avatar { width: 30px; height: 30px; border-radius: 999px; background: var(--er-accent-soft); color: var(--er-accent);
    display: inline-flex; align-items: center; justify-content: center; font-size: 0.82rem; font-weight: 600; flex: none; }
  .er-user-name { font-size: 0.9rem; font-weight: 500; color: var(--er-ink); line-height: 1.25; }
  .er-user-mail { font-size: 0.78rem; color: var(--er-faint); overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
    max-width: 180px; }

  /* status badges and citation chips */
  .er-badge { display: inline-flex; align-items: center; gap: 0.4rem; padding: 0.15rem 0.6rem; border-radius: 999px;
    font-size: 0.78rem; font-weight: 500; white-space: nowrap; }
  .er-badge::before { content: ""; width: 6px; height: 6px; border-radius: 999px; background: currentColor; }
  .er-badge.ok   { color: var(--er-ok);   background: var(--er-ok-soft); }
  .er-badge.warn { color: var(--er-warn); background: var(--er-warn-soft); }
  .er-badge.bad  { color: var(--er-bad);  background: var(--er-bad-soft); }
  .er-badge.info { color: var(--er-info); background: var(--er-info-soft); }
  .er-cite { display: inline-block; margin-left: 0.25rem; padding: 0 0.35rem; border-radius: 4px; background: var(--er-accent-soft);
    color: var(--er-accent); font-size: 0.72rem; font-weight: 600; line-height: 1.55; vertical-align: 1px;
    font-variant-numeric: tabular-nums; }
  .er-flag { color: var(--er-warn); font-size: 0.82rem; margin-left: 0.35rem; }

  /* answer and evidence: the answer reads like prose */
  .er-answer { max-width: 70ch; }
  .er-sentence { margin: 0 0 0.7rem 0; color: var(--er-ink); font-size: 1.0625rem; line-height: 1.75; }
  .er-sentence:last-child { margin-bottom: 0; }
  .er-question { font-size: 1.35rem; font-weight: 600; letter-spacing: -0.015em; color: var(--er-ink); margin: 0 0 0.6rem 0;
    line-height: 1.35; }
  .er-evidence-head { font-size: 0.9rem; color: var(--er-ink); font-weight: 600; display: flex; align-items: center;
    gap: 0.2rem; flex-wrap: wrap; }
  .er-evidence-head .er-cite { margin-left: 0; margin-right: 0.4rem; }
  .er-passage { font-size: 0.92rem; line-height: 1.7; color: var(--er-ink); white-space: pre-wrap; max-width: 75ch; }
  .er-note { border-left: 2px solid var(--er-line-hi); padding: 0.35rem 0.9rem; color: var(--er-muted); font-size: 0.9rem;
    margin: 0.8rem 0; max-width: 70ch; }
  .er-prov { display: flex; flex-wrap: wrap; gap: 0.35rem 1.1rem; margin: 0.8rem 0 0.2rem 0; font-size: 0.85rem; color: var(--er-ink); }
  .er-prov-item { display: inline-flex; gap: 0.35rem; }
  .er-prov-k { color: var(--er-faint); }
  .er-prov-note { font-size: 0.85rem; color: var(--er-muted); margin: 0.15rem 0 1.1rem 0; max-width: 70ch; }

  /* home */
  h1.er-hero-title { font-size: clamp(2.3rem, 4.6vw, 3.4rem) !important; line-height: 1.1 !important;
    letter-spacing: -0.03em !important; font-weight: 650 !important; color: var(--er-ink); margin: 0 0 1.1rem 0; padding: 0; }
  .er-hero-title em { font-style: normal; color: var(--er-accent); }
  .er-lead { font-size: 1.15rem; line-height: 1.65; color: var(--er-muted); max-width: 56ch; margin: 0 0 1.6rem 0; }
  .er-fact { font-size: 0.875rem; color: var(--er-faint); margin: 1.1rem 0 0 0; }
  [data-enter] { animation: er-enter .6s var(--er-ease) both; }
  [data-enter="2"] { animation-delay: .08s; }
  [data-enter="3"] { animation-delay: .16s; }
  .er-frame { border: 1px solid var(--er-line); border-radius: 12px; background: var(--er-bg); box-shadow: var(--er-shadow);
    padding: 1.4rem 1.5rem; }
  .er-frame-q { font-size: 1rem; font-weight: 600; color: var(--er-ink); margin: 0 0 0.6rem 0; line-height: 1.4; }
  .er-frame-s { font-size: 0.95rem; color: var(--er-ink); line-height: 1.7; margin: 0.55rem 0 0 0; }
  .er-frame-ev { border-top: 1px solid var(--er-line); padding: 0.75rem 0 0 0; margin-top: 0.9rem; font-size: 0.86rem;
    color: var(--er-muted); line-height: 1.6; }
  .er-frame-src { font-size: 0.8rem; color: var(--er-faint); margin-bottom: 0.25rem; }
  .er-frame-src .er-cite { margin: 0 0.4rem 0 0; }
  .er-mark { background: var(--er-accent-soft); color: var(--er-ink); border-radius: 3px; padding: 0 0.1rem; }
  .er-section-title { font-size: 1.5rem; font-weight: 600; letter-spacing: -0.02em; color: var(--er-ink); margin: 0 0 0.4rem 0; }
  .er-step-n { font-size: 0.85rem; font-weight: 600; color: var(--er-accent); margin: 0 0 0.4rem 0; font-variant-numeric: tabular-nums; }
  .er-step-t { font-size: 1.02rem; font-weight: 600; color: var(--er-ink); margin: 0 0 0.3rem 0; }
  .er-step-p { font-size: 0.93rem; color: var(--er-muted); line-height: 1.6; margin: 0; max-width: 40ch; }
  .er-rule { border: 0; border-top: 1px solid var(--er-line); margin: 3rem 0 2.2rem 0; }

  /* account page */
  .er-auth-panel { padding: 0.4rem 0 0 0; }
  .er-auth-title { font-size: 1.6rem; font-weight: 600; line-height: 1.25; letter-spacing: -0.02em; color: var(--er-ink);
    margin: 0.9rem 0 0.7rem 0; max-width: 22ch; }
  .er-auth-list { list-style: none; padding: 0; margin: 1.4rem 0 0 0; }
  .er-auth-list li { font-size: 0.95rem; color: var(--er-muted); padding: 0.55rem 0; margin: 0; display: flex; gap: 0.7rem; }
  .er-auth-list li b { color: var(--er-accent); font-weight: 600; }
  .er-or { display: flex; align-items: center; gap: 0.8rem; margin: 1rem 0; color: var(--er-faint); font-size: 0.82rem; }
  .er-or::before, .er-or::after { content: ""; flex: 1; height: 1px; background: var(--er-line); }

  /* opening animation (once per visit): soft entrance, held until the page is ready, then a cross-dissolve */
  .er-intro { position: fixed; inset: 0; z-index: 999999; background: var(--er-bg); display: flex; align-items: center;
    justify-content: center; pointer-events: none;
    transition: opacity .8s cubic-bezier(.4, 0, .2, 1), visibility 0s linear .8s, background-color .4s ease;
    animation: er-intro-out .6s var(--er-ease) 21s forwards; }  /* safety net; normally dissolved by INTRO_JS */
  .er-intro.er-done { animation: none; opacity: 0; visibility: hidden; }
  .er-intro-stage { display: flex; flex-direction: column; align-items: center; gap: 0.9rem;
    animation: er-stage-in .7s cubic-bezier(.2, .7, .2, 1) both;
    transition: transform .8s cubic-bezier(.4, 0, .2, 1), filter .8s cubic-bezier(.4, 0, .2, 1); }
  .er-intro.er-done .er-intro-stage { transform: translateY(-8px) scale(1.03); filter: blur(3px); }
  .er-intro-bar { width: 96px; height: 2px; border-radius: 2px; background: var(--er-line); overflow: hidden;
    opacity: 0; animation: er-rise .5s var(--er-ease) 1.1s forwards; }
  .er-intro-bar::after { content: ""; display: block; width: 40%; height: 100%; border-radius: 2px;
    background: var(--er-accent); animation: er-slide 1.2s ease-in-out 1.1s infinite; }
  .er-intro .er-doc { stroke-dasharray: 220; stroke-dashoffset: 220; animation: er-draw .9s var(--er-ease) .15s forwards; }
  .er-intro .er-line { stroke-dasharray: 40; stroke-dashoffset: 40; animation: er-draw .4s var(--er-ease) .6s forwards; }
  .er-intro .er-tick { stroke-dasharray: 40; stroke-dashoffset: 40; animation: er-draw .4s var(--er-ease) .9s forwards; }
  .er-intro-name { font-size: 1.4rem; font-weight: 650; letter-spacing: -0.02em; color: var(--er-ink); opacity: 0;
    animation: er-rise .6s var(--er-ease) .8s forwards; }
  .er-intro-name span { color: var(--er-accent); }

  @media (prefers-reduced-motion: reduce) { .er-intro { display: none; } }
}

@keyframes er-enter { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }
@keyframes er-draw { to { stroke-dashoffset: 0; } }
@keyframes er-rise { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: none; } }
@keyframes er-intro-out { to { opacity: 0; visibility: hidden; } }
@keyframes er-slide { from { transform: translateX(-100%); } to { transform: translateX(250%); } }
@keyframes er-stage-in { from { opacity: 0; transform: scale(.96); filter: blur(4px); } to { opacity: 1; transform: none; filter: none; } }

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation-duration: 0.001ms !important; animation-delay: 0s !important;
    animation-iteration-count: 1 !important; transition: none !important; }
}
</style>
""".replace("__FONTS__", FONTS)

# A page outline with two text lines and a check: "the answer, with its evidence". Colours follow the theme.
BRAND_MARK = """<svg width="{size}" height="{size}" viewBox="0 0 40 40" fill="none" aria-hidden="true">
<path class="er-doc" d="M11 5.5h12.5L31 13v21.5H11z" style="stroke:var(--er-accent)" stroke-width="2" stroke-linejoin="round"/>
<path class="er-doc" d="M23.5 5.5V13H31" style="stroke:var(--er-accent)" stroke-width="2" stroke-linejoin="round"/>
<path class="er-line" d="M15.5 18.5h11" style="stroke:var(--er-faint)" stroke-width="2" stroke-linecap="round"/>
<path class="er-line" d="M15.5 23.5h7" style="stroke:var(--er-faint)" stroke-width="2" stroke-linecap="round"/>
<path class="er-tick" d="M19.5 29.5l3 3 6-6.5" style="stroke:var(--er-ok)" stroke-width="2.2" stroke-linecap="round"
  stroke-linejoin="round"/>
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
        f'<div class="er-intro" aria-hidden="true"><div class="er-intro-stage">{brand_mark(76)}'
        '<div class="er-intro-name">Evidence<span>RAG</span></div><div class="er-intro-bar"></div></div></div>',
        unsafe_allow_html=True,
    )
    _intro_watcher(key="intro-watcher")


# Smooth loading and navigation (runs once per page load; everything is skipped under reduced motion):
#   * Opening: the intro is an opaque full-screen layer, so the page loads unseen underneath it. (The page area is
#     never hidden itself: the intro lives inside it and would disappear too.) When the page is ready — Streamlit has finished running the
#     page (``data-test-script-state``), nothing has changed for 350 ms, fonts are loaded and the logo has had 1.4 s —
#     the intro dissolves (0.8 s) while the page's sections fade and rise into place one after another.
#     A 20 s cap never leaves anyone stuck.
#   * Navigation: when the URL path changes, the old page fades out quickly; once the new page has finished loading
#     it fades in, instead of swapping abruptly.
INTRO_JS = """
export default function () {
  const rootEl = document.documentElement;
  if (rootEl.dataset.erMotion) return;  // one controller per page load, however often the component mounts
  rootEl.dataset.erMotion = '1';
  // Start the intro in the theme the page will settle on: the visitor's saved choice, else Light (theme_toggle pins
  // Light on a first visit even when the computer is in dark mode), so the intro never changes colour midway.
  rootEl.dataset.erTheme = (localStorage.getItem('er-theme') || 'Light') === 'Dark' ? 'dark' : 'light';
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const ease = 'cubic-bezier(.2, .7, .2, 1)';
  // The page's top-level sections (not the one holding the intro), then the sidebar.
  const sections = () => {
    const blocks = [...document.querySelectorAll(
      '[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > *')]
      .filter((el) => !el.querySelector('.er-intro') && el.getBoundingClientRect().height > 0);
    const side = document.querySelector('[data-testid="stSidebarContent"]') ||
                 document.querySelector('[data-testid="stSidebar"]');
    return side ? [...blocks, side] : blocks;
  };
  const scriptRunning = () => {
    const app = document.querySelector('[data-testid="stApp"]');
    const state = app ? app.getAttribute('data-test-script-state') : 'running';
    return state === 'running' || state === 'initial' || state === 'rerunRequested';
  };
  const rise = (el, delay) => el.animate(
    [{ opacity: 0, transform: 'translateY(12px)' }, { opacity: 1, transform: 'none' }],
    { duration: 800, delay, easing: ease, fill: 'backwards' });

  // ---- opening
  const started = performance.now();
  const MIN_MS = 1400, QUIET_MS = 350, MAX_MS = 20000;
  let lastChange = performance.now();
  const observer = new MutationObserver(() => { lastChange = performance.now(); });
  observer.observe(document.body, { subtree: true, childList: true, characterData: true });
  const reveal = (intro) => {
    observer.disconnect();
    const fonts = document.fonts && document.fonts.ready ? document.fonts.ready : Promise.resolve();
    Promise.race([fonts, new Promise((r) => setTimeout(r, 1500))]).then(() => {
      // Start the sections at opacity 0 in the same frame the intro begins to fade (it is still opaque then),
      // so nothing flashes; they rise in, staggered, while the intro dissolves above them.
      if (!reduce) sections().forEach((el, i) => rise(el, 120 + Math.min(i, 8) * 45));
      intro.classList.add('er-done');
    });
  };
  const check = () => {
    const intro = document.querySelector('.er-intro');
    if (!intro) { observer.disconnect(); return; }
    const now = performance.now();
    const ready = now - started > MIN_MS && !scriptRunning() && now - lastChange > QUIET_MS;
    if (ready || now - started > MAX_MS) { reveal(intro); return; }
    setTimeout(check, 80);
  };
  setTimeout(check, 80);

  // ---- page-to-page navigation
  if (reduce) return;
  let path = location.pathname, pending = null, fadeOut = null;
  setInterval(() => {
    const main = document.querySelector('[data-testid="stMain"]');
    if (!main) return;
    if (location.pathname !== path) {
      path = location.pathname;
      pending = performance.now();
      fadeOut = main.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 160, easing: 'ease-out', fill: 'forwards' });
    }
    if (pending !== null && (!scriptRunning() || performance.now() - pending > 4000)) {
      pending = null;
      if (fadeOut) { fadeOut.cancel(); fadeOut = null; }
      main.animate([{ opacity: 0, transform: 'translateY(8px)' }, { opacity: 1, transform: 'none' }],
                   { duration: 420, easing: ease, fill: 'backwards' });
    }
  }, 60);
}
"""

_intro_watcher = st.components.v2.component("evidencerag.intro_watcher", js=INTRO_JS, isolate_styles=False)


PROVIDER_LABELS = {"gemini": "Google", "groq": "Groq", "openrouter": "OpenRouter"}
_WORD_LABELS = {"gpt": "GPT", "oss": "OSS", "it": "", "qwen": "Qwen", "gemma": "Gemma", "gemini": "Gemini",
                "flash": "Flash", "lite": "Lite", "pro": "Pro", "llama": "Llama", "mistral": "Mistral"}


def model_label(model_id: str | None) -> str:
    """'openai/gpt-oss-120b' → 'GPT-OSS 120B'; 'gemini-3.5-flash-lite' → 'Gemini 3.5 Flash Lite'."""
    if not model_id:
        return "—"
    if model_id.startswith("mock"):
        return "Offline test model"
    name = model_id.split("/")[-1].removesuffix(":free")
    if name.startswith("gpt-oss-"):
        return "GPT-OSS " + name.removeprefix("gpt-oss-").upper()
    words = []
    for part in name.split("-"):
        label = _WORD_LABELS.get(part.lower())
        if label is None:
            label = part.upper() if part[:-1].isdigit() and part[-1:].lower() == "b" else (
                part if part[:1].isdigit() else part.capitalize())
        if label:
            words.append(label)
    return " ".join(words)


def provenance(result: dict) -> str:
    """One line under an answer: which model answered, how passages were found, and the answer depth."""
    retrieval = result.get("retrieval") or {}
    gen = result.get("generation") or {}
    items = []
    if gen.get("model"):
        model = model_label(gen["model"])
        if gen.get("provider") in PROVIDER_LABELS:
            model += f" · {PROVIDER_LABELS[gen['provider']]}"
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
        notes.append(f"{esc(model_label(gen['primary_model']))} was busy or out of free quota, so the next model "
                     "in line answered.")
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
