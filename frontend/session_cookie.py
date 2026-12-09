"""Keep a sign-in across visits on the same device for 30 days (the server's session lifetime).

* After sign-in, a small v2 component (JavaScript in the app page) stores the session token in a first-party cookie:
  ``SameSite=Strict``, ``Secure`` on HTTPS, ``Max-Age`` = the session's remaining lifetime. Each browser/device has its
  own session; signing out on one device does not affect the others.
* On the next visit, Streamlit passes the cookies of the initial request to the app (``st.context.cookies``). The token
  is checked with the API (``/api/auth/me``); a valid one signs the user in, an expired or revoked one is deleted.
* Signing out revokes the session on the server and deletes the cookie. Only a hash of the token is stored server-side.

The cookie cannot be HttpOnly (Streamlit offers no server-side cookie API), so it is readable by scripts on this page;
the app escapes all user and document text it renders, which is the protection against script injection.
"""

from __future__ import annotations

from datetime import UTC, datetime

import api_client as api
import streamlit as st

COOKIE = "er_session"
DEFAULT_MAX_AGE_S = 30 * 24 * 3600

_JS = """
export default function (component) {
  const { data } = component;
  if (!data) return;
  const name = data.name;
  const secure = location.protocol === 'https:' ? '; Secure' : '';
  const current = () => {
    const hit = document.cookie.split('; ').find((c) => c.startsWith(name + '='));
    return hit ? decodeURIComponent(hit.slice(name.length + 1)) : '';
  };
  if (data.token) {
    if (current() !== data.token) {
      document.cookie = `${name}=${encodeURIComponent(data.token)}; Max-Age=${data.max_age}; Path=/; SameSite=Strict${secure}`;
    }
  } else if (data.clear && current()) {
    document.cookie = `${name}=; Max-Age=0; Path=/; SameSite=Strict${secure}`;
  }
}
"""

_component = st.components.v2.component("evidencerag.session_cookie", js=_JS, isolate_styles=False)


def restore_sign_in() -> None:
    """Once per browser session: sign the user in from a remembered cookie, if it is still valid."""
    if st.session_state.get("auth") or st.session_state.get("cookie_checked"):
        return
    st.session_state.cookie_checked = True
    token = st.context.cookies.get(COOKIE)
    if not token:
        return
    try:
        user = api.me(token)
    except api.ApiError as exc:
        if exc.status in (401, 403):
            st.session_state.forget_cookie = True  # expired or signed out elsewhere: drop the stale cookie
        return
    st.session_state.auth = {"token": token, "user": user, "expires_at": None}


def sync_cookie() -> None:
    """Write the current session to the cookie, or delete it after sign-out / expiry. Renders nothing visible."""
    auth = st.session_state.get("auth")
    if auth:
        max_age = DEFAULT_MAX_AGE_S
        if auth.get("expires_at"):
            remaining = datetime.fromisoformat(auth["expires_at"]) - datetime.now(UTC)
            max_age = max(60, int(remaining.total_seconds()))
        data = {"name": COOKIE, "token": auth["token"], "max_age": max_age}
    else:
        data = {"name": COOKIE, "token": None, "clear": bool(st.session_state.get("forget_cookie"))}
    _component(data=data, key="session-cookie")
