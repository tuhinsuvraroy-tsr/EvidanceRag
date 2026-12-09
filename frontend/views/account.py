"""Sign in (e-mail or username + password) or create an account (username + e-mail + password)."""

from __future__ import annotations

import api_client as api
import streamlit as st
import ui
from google_button import google_sign_in_button

panel, middle = st.columns([1, 1.05], gap="large")
with panel:
    st.markdown(
        f'<div class="er-auth-panel" data-enter="1">{ui.brand_mark(36)}'
        '<p class="er-eyebrow" style="margin-top:1.2rem">Your research library</p>'
        '<p class="er-auth-title">Every answer comes with the page it was taken from.</p>'
        '<p class="er-meta">One account keeps your PDFs and your past questions together, visible only to you.</p>'
        '<ul class="er-auth-list">'
        "<li><b>01</b><span>Upload text-based PDFs, up to 10 at a time.</span></li>"
        "<li><b>02</b><span>Ask across all of them, or pick a few.</span></li>"
        "<li><b>03</b><span>Open the cited page to check any sentence.</span></li>"
        "</ul></div>",
        unsafe_allow_html=True,
    )
with middle:
    st.markdown('<div data-enter="2"><p class="er-eyebrow">Account</p></div>', unsafe_allow_html=True)
    st.title("Welcome back" if st.session_state.get("auth_mode") != "Create account" else "Create your account")
    creating = st.session_state.get("auth_mode") == "Create account"
    st.markdown('<p class="er-subtitle">'
                + ("Pick a username and add your e-mail. You can sign in with either." if creating
                   else "Sign in with your e-mail or username.") + "</p>", unsafe_allow_html=True)
    try:
        options = api.auth_options()
    except api.ApiError as exc:
        ui.show_api_error(exc)
        st.stop()

    modes = ["Sign in", "Create account"] if options["signup_open"] else ["Sign in"]
    if st.session_state.get("auth_mode") not in modes:
        st.session_state.auth_mode = "Sign in"
    mode = st.segmented_control("Account", modes, key="auth_mode", label_visibility="collapsed") or "Sign in"

    def signed_in(auth: dict) -> None:
        st.session_state.auth = auth
        st.session_state.setdefault("after_sign_in", "ask")
        st.rerun()

    if options.get("google_client_id"):
        credential = google_sign_in_button(options["google_client_id"],
                                           text="signup_with" if mode == "Create account" else "continue_with")
        if credential:
            try:
                signed_in(api.google_login(credential))
            except api.ApiError as exc:
                ui.show_api_error(exc)
        st.markdown('<div class="er-or"><span>or with e-mail</span></div>', unsafe_allow_html=True)

    if mode == "Create account":
        with st.form("sign-up"):
            username = st.text_input("Username", autocomplete="username",
                                     help="3–32 characters: lowercase letters, digits, '.', '-' or '_'.")
            email = st.text_input("E-mail", autocomplete="email", placeholder="you@example.com")
            password = st.text_input("Password", type="password", help="At least 8 characters.",
                                     autocomplete="new-password")
            confirm = st.text_input("Confirm password", type="password", autocomplete="new-password")
            code = (st.text_input("Sign-up code", type="password", help="Ask the owner of this deployment.")
                    if options["signup_code_required"] else None)
            if st.form_submit_button("Create account", type="primary", use_container_width=True):
                if password != confirm:
                    st.error("The passwords do not match.", icon=":material/error:")
                else:
                    try:
                        signed_in(api.register(username, email, password, code))
                    except api.ApiError as exc:
                        ui.show_api_error(exc)
        st.caption("Already have an account? Choose **Sign in** above.")
    else:
        with st.form("sign-in"):
            login_name = st.text_input("E-mail or username", autocomplete="username")
            password = st.text_input("Password", type="password", autocomplete="current-password")
            if st.form_submit_button("Sign in", type="primary", use_container_width=True):
                try:
                    signed_in(api.login(login_name, password))
                except api.ApiError as exc:
                    ui.show_api_error(exc)
        if options["signup_open"]:
            st.caption("New here? Choose **Create account** above."
                       + (" Signed up with Google? Use the Google button." if options.get("google_client_id") else ""))

    st.caption("Your password is stored only as a salted hash. With Google, we keep only your e-mail address "
               "and a Google account id, never your Google password. Do not upload confidential documents to a "
               "public demo.")
