"""Light / dark switch for the sidebar (a Streamlit v2 component; its JavaScript runs in the app page).

Streamlit's own menu (⋮) has a System / Light / Dark selector that recolours every widget instantly, and it
remembers the choice per page in localStorage (``stActiveTheme-<path>-v2``). This component:

* makes **Light** the default on a first visit, even when the visitor's computer is in dark mode;
* switches theme by selecting the matching item in Streamlit's menu — no page reload, so the user stays signed in;
* copies the choice to every page's storage key, so it holds after a reload on any page;
* sets ``<html data-er-theme="light|dark">`` from the real background colour, which drives the app's own CSS
  tokens in ``ui.py`` (also when the theme is changed from Streamlit's menu directly).
"""

from __future__ import annotations

import streamlit as st

_JS = """
export default function (component) {
  const { parentElement, data } = component;
  const button = parentElement.querySelector('.er-theme-btn');
  const label = parentElement.querySelector('.er-theme-label');
  const paths = (data && data.paths) || ['/'];
  const PREF = 'er-theme';
  const storageKey = (p) => `stActiveTheme-${p}-v2`;

  const isDark = () => {
    const app = document.querySelector('.stApp');
    const rgb = app ? getComputedStyle(app).backgroundColor.match(/\\d+/g) : null;
    if (!rgb) return false;
    const [r, g, b] = rgb.map(Number);
    return 0.299 * r + 0.587 * g + 0.114 * b < 128;
  };
  const preferred = () => localStorage.getItem(PREF) || 'Light';
  const remember = (mode) => {
    localStorage.setItem(PREF, mode);
    paths.forEach((p) => localStorage.setItem(storageKey(p), JSON.stringify(mode)));
  };
  const paint = () => {
    const dark = isDark();
    document.documentElement.dataset.erTheme = dark ? 'dark' : 'light';
    if (button) {
      button.setAttribute('aria-pressed', String(dark));
      label.textContent = dark ? 'Dark mode on' : 'Dark mode off';
    }
  };
  const applyThroughMenu = (mode) => {
    const menu = document.querySelector('button[aria-label="Main menu"]') ||
                 document.querySelector('[data-testid="stMainMenu"] button');
    if (!menu) return false;
    window.__erThemeBusyUntil = Date.now() + 1500;  // the watcher must not record the old theme meanwhile
    menu.click();
    let tries = 0;
    const pick = () => {
      const item = [...document.querySelectorAll('[role="menuitemradio"]')]
        .find((el) => el.innerText.trim().endsWith(mode));
      if (item) {
        item.click();
        document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
        document.body.click();
        setTimeout(paint, 120);
      } else if (tries++ < 20) {
        setTimeout(pick, 25);
      }
    };
    setTimeout(pick, 25);
    return true;
  };
  const ensure = (mode) => {
    remember(mode);
    if (isDark() !== (mode === 'Dark')) applyThroughMenu(mode);
    paint();
  };

  if (button && !button.dataset.bound) {
    button.dataset.bound = '1';
    button.addEventListener('click', () => ensure(isDark() ? 'Light' : 'Dark'));
  }
  if (!window.__erThemeWatcher) {
    // Follow changes made from Streamlit's own menu, and keep <html data-er-theme> in step.
    window.__erThemeWatcher = setInterval(() => {
      const actual = isDark() ? 'Dark' : 'Light';
      const busy = (window.__erThemeBusyUntil || 0) > Date.now();
      if (!busy && localStorage.getItem(PREF) && actual !== preferred() && !document.querySelector('[role="menuitemradio"]')) {
        remember(actual);
      }
      paint();
    }, 700);
    window.__erThemeBusyUntil = Date.now() + 1500;
    setTimeout(() => ensure(preferred()), 150);  // first load: Light unless the visitor chose Dark before
  }
  paint();
}
"""

_CSS = """
.er-theme-btn { display: flex; align-items: center; gap: 0.6rem; width: 100%; padding: 0.45rem 0.1rem; border: 0;
  background: transparent; color: inherit; font: inherit; font-size: 0.9rem; cursor: pointer; border-radius: 6px; }
.er-theme-btn:focus-visible { outline: 2px solid var(--er-accent, #0f6b63); outline-offset: 2px; }
.er-theme-track { position: relative; width: 34px; height: 20px; border-radius: 999px; flex: none;
  background: var(--er-line-hi, #d6d3d1); transition: background-color .15s; }
.er-theme-track::after { content: ""; position: absolute; top: 2px; left: 2px; width: 16px; height: 16px;
  border-radius: 999px; background: #ffffff; transition: transform .15s; box-shadow: 0 1px 2px rgba(0,0,0,.2); }
.er-theme-btn[aria-pressed="true"] .er-theme-track { background: var(--er-accent, #7fc8bd); }
.er-theme-btn[aria-pressed="true"] .er-theme-track::after { transform: translateX(14px); }
"""

_component = st.components.v2.component(
    "evidencerag.theme_toggle",
    html='<button class="er-theme-btn" type="button" aria-pressed="false">'
         '<span class="er-theme-track" aria-hidden="true"></span><span class="er-theme-label">Dark mode off</span>'
         "</button>",
    css=_CSS,
    js=_JS,
    isolate_styles=False,
)


def theme_toggle(page_paths: list[str]) -> None:
    """Render the switch. ``page_paths`` are the URL paths of every page (each has its own storage key)."""
    _component(data={"paths": page_paths}, key="theme-toggle")
