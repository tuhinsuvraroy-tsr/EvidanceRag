"""'Continue with Google' button (Google Identity Services), as a Streamlit v2 component.

The button runs in the app page (v2 components are not iframed), so Google sees the app's own origin, which
must be listed under "Authorized JavaScript origins" of the OAuth client. Google returns an ID token
(``credential``) to the browser; the component hands it to Python, and the API verifies it with Google's keys.
"""

from __future__ import annotations

import streamlit as st

_JS = """
export default function (component) {
  const { parentElement, data, setTriggerValue } = component;
  const target = parentElement.querySelector('.er-gsi');
  if (!target || !data || !data.client_id) return;

  const themeNow = () => (document.documentElement.dataset.erTheme === 'dark' ? 'filled_black' : 'outline');
  let rendered = null;
  const render = () => {
    rendered = themeNow();
    google.accounts.id.initialize({
      client_id: data.client_id,
      callback: (response) => setTriggerValue('credential', response.credential),
      ux_mode: 'popup',
      auto_select: false,
      cancel_on_tap_outside: true,
      itp_support: true,
    });
    target.replaceChildren();
    google.accounts.id.renderButton(target, {
      type: 'standard', theme: rendered, size: 'large', shape: 'rectangular',
      text: data.text || 'continue_with', logo_alignment: 'left',
      width: Math.max(220, Math.min(400, Math.floor(target.getBoundingClientRect().width || 360))),
    });
  };

  // Follow the light/dark switch: outlined button on white, filled on dark.
  if (target.__erThemeWatch) clearInterval(target.__erThemeWatch);
  target.__erThemeWatch = setInterval(() => {
    if (!document.body.contains(target)) return clearInterval(target.__erThemeWatch);
    if (rendered && rendered !== themeNow() && window.google && google.accounts) render();
  }, 800);

  if (window.google && window.google.accounts && window.google.accounts.id) {
    render();
    return;
  }
  let script = document.querySelector('script[data-er-gsi]');
  if (!script) {
    script = document.createElement('script');
    script.src = 'https://accounts.google.com/gsi/client';
    script.async = true;
    script.dataset.erGsi = '1';
    document.head.appendChild(script);
  }
  script.addEventListener('load', render, { once: true });
}
"""

_component = st.components.v2.component(
    "evidencerag.google_sign_in",
    html='<div class="er-gsi" style="min-height:44px;display:flex;justify-content:center"></div>',
    js=_JS,
    isolate_styles=False,
)


def google_sign_in_button(client_id: str, *, text: str = "continue_with", key: str = "google-sign-in") -> str | None:
    """Render the button; return Google's ID token once the user has chosen an account, else None."""
    result = _component(data={"client_id": client_id, "text": text}, key=key, on_credential_change=lambda: None)
    return getattr(result, "credential", None)
