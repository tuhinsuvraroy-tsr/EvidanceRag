"""Thin HTTP client for the EvidenceRAG API. The frontend never imports the RAG core."""

from __future__ import annotations

import os
from dataclasses import dataclass

import httpx
import streamlit as st


@dataclass
class ApiError(Exception):
    code: str
    message: str
    status: int = 0

    def __str__(self) -> str:
        return self.message


def _base_url() -> str:
    return os.environ.get("EVIDENCERAG_API_URL", "http://127.0.0.1:8000").rstrip("/")


@st.cache_resource
def _client() -> httpx.Client:
    headers = {}
    token = os.environ.get("EVIDENCERAG_API_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return httpx.Client(base_url=_base_url(), headers=headers, timeout=httpx.Timeout(180, connect=5))


def _session_id() -> str:
    if "client_id" not in st.session_state:
        import uuid

        st.session_state.client_id = uuid.uuid4().hex
    return st.session_state.client_id


def signed_in_user() -> dict | None:
    auth = st.session_state.get("auth")
    return auth["user"] if auth else None


def _request(method: str, path: str, **kwargs) -> httpx.Response:
    headers = kwargs.pop("headers", {}) | {"x-evidencerag-client": _session_id()}
    auth = st.session_state.get("auth")
    explicit = kwargs.pop("session_token", None)  # checking a remembered token before it is in use
    if explicit:
        headers["x-evidencerag-session"] = explicit
    elif auth:
        headers["x-evidencerag-session"] = auth["token"]
    try:
        response = _client().request(method, path, headers=headers, **kwargs)
    except httpx.ConnectError as exc:
        raise ApiError("api_unreachable", "The EvidenceRAG API is not reachable. Is the backend running?") from exc
    except httpx.TimeoutException as exc:
        raise ApiError("api_timeout", "The request timed out. Please try again.") from exc
    if response.status_code >= 400:
        try:
            error = response.json().get("error") or {}
            if isinstance(response.json().get("detail"), list):  # FastAPI request-validation errors
                error = {"code": "invalid_input", "message": response.json()["detail"][0].get("msg", "Invalid input.")}
        except ValueError:
            error = {}
        if error.get("code") == "session_expired" and auth:
            # The sign-in ended (expired, or signed out elsewhere): go back to the sign-in screen.
            st.session_state.pop("auth", None)
            st.session_state.forget_cookie = True
            st.session_state.auth_notice = "Your session has ended. Please sign in again."
            st.rerun()
        raise ApiError(error.get("code", "http_error"), error.get("message", f"HTTP {response.status_code}"),
                       response.status_code)
    return response


# ----------------------------------------------------------------------------- accounts


def auth_options() -> dict:
    return _request("GET", "/api/auth/options").json()


def login(login_name: str, password: str) -> dict:
    """Sign in with a username or an e-mail address."""
    return _request("POST", "/api/auth/login", json={"login": login_name, "password": password}).json()


def google_login(credential: str) -> dict:
    """Sign in (or sign up) with a Google ID token."""
    return _request("POST", "/api/auth/google", json={"credential": credential}).json()


def register(username: str, email: str, password: str, signup_code: str | None = None) -> dict:
    body = {"username": username, "email": email, "password": password, "signup_code": signup_code or None}
    return _request("POST", "/api/auth/register", json=body).json()


def me(session_token: str) -> dict:
    """The user a session token belongs to (raises ApiError 401 when it expired or was revoked)."""
    return _request("GET", "/api/auth/me", session_token=session_token).json()


def logout() -> None:
    _request("POST", "/api/auth/logout")


# ----------------------------------------------------------------------------- chats


def conversations() -> list[dict]:
    return _request("GET", "/api/conversations").json()


def conversation(conv_id: str) -> dict:
    return _request("GET", f"/api/conversations/{conv_id}").json()


def delete_conversation(conv_id: str) -> None:
    _request("DELETE", f"/api/conversations/{conv_id}")


def health() -> dict:
    return _request("GET", "/api/health").json()


def system() -> dict:
    return _request("GET", "/api/system").json()


def collections() -> dict[str, int]:
    return _request("GET", "/api/collections").json()


def documents(collection: str | None = None) -> list[dict]:
    params = {"collection": collection} if collection else None
    return _request("GET", "/api/documents", params=params).json()


def upload(files: list[tuple[str, bytes]], collection: str) -> dict:
    payload = [("files", (name, data, "application/pdf")) for name, data in files]
    return _request("POST", "/api/documents", files=payload, data={"collection": collection}).json()


def delete_document(doc_id: str) -> None:
    _request("DELETE", f"/api/documents/{doc_id}")


def reprocess(doc_id: str) -> dict:
    return _request("POST", f"/api/documents/{doc_id}/reprocess").json()


def document_file(doc_id: str) -> bytes:
    """The original uploaded PDF."""
    return _request("GET", f"/api/documents/{doc_id}/file").content


def page_text(doc_id: str, page: int) -> dict:
    return _request("GET", f"/api/documents/{doc_id}/pages/{page}").json()


def page_image(doc_id: str, page: int) -> bytes:
    return _request("GET", f"/api/documents/{doc_id}/pages/{page}/image", params={"zoom": 1.6}).content


def models() -> list[dict]:
    """Answer models in fallback order, with whether each is resting after hitting a limit."""
    return _request("GET", "/api/models").json()


def ask(question: str, collection: str, doc_ids: list[str] | None, top_k: int, mode: str,
        conversation_id: str | None = None, model: str | None = None) -> dict:
    body = {"question": question, "collection": collection, "doc_ids": doc_ids, "top_k": top_k, "mode": mode,
            "conversation_id": conversation_id, "model": model}
    return _request("POST", "/api/ask", json=body).json()


def reconcile() -> dict:
    return _request("POST", "/api/maintenance/reconcile").json()
