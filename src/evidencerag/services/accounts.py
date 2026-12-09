"""User accounts: sign-up, sign-in, sessions, and per-user chat history.

Security choices (see SECURITY notes in the README):
* Passwords are hashed with scrypt (memory-hard, Python standard library) and a random 16-byte salt.
  Hash parameters are stored with each hash so they can be raised later without breaking old accounts.
* Sign-in returns a random 256-bit session token. Only its SHA-256 is stored, so a database leak does
  not expose usable tokens. Tokens expire after ``session_ttl_hours``; signing out deletes them.
* Users sign up with a username, an e-mail address and a password, and sign in with either the username or
  the e-mail address. E-mail addresses are stored lower-cased and never logged.
* "Continue with Google": the browser gets an ID token from Google Identity Services; the server verifies its
  signature, audience (our client ID), issuer and expiry with Google's public keys before trusting it. A Google
  identity (``sub``) maps to one account. If a password account already uses the same e-mail, Google sign-in is
  refused instead of linked: e-mails typed at sign-up are not verified, so linking would let whoever registered
  that address first share the Google user's account.
* Wrong username/e-mail and wrong password produce the same error, and an unknown username still costs one
  hash computation, so responses do not reveal which usernames exist.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import re
import secrets
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

from pydantic import BaseModel

from evidencerag.config import Settings
from evidencerag.errors import Conflict, Forbidden, NotFound, ProviderError, Unauthorized, ValidationError
from evidencerag.models import ChatMessage, Conversation, User
from evidencerag.storage.accounts import AccountStore

log = logging.getLogger(__name__)

USERNAME_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{2,31}$")
# Pragmatic check (one @, a dot in the domain, no spaces); deliverability is not verified.
EMAIL_RE = re.compile(r"^[a-z0-9.!#$%&'*+/=?^_`{|}~-]+@[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9-]{1,63})+$")
MAX_EMAIL = 254
MIN_PASSWORD, MAX_PASSWORD = 8, 128
_SCRYPT_N, _SCRYPT_R, _SCRYPT_P = 2**14, 8, 1  # ~16 MiB per hash
_MAXMEM = 64 * 1024 * 1024


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P,
                            dklen=32, maxmem=_MAXMEM)
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${_b64(salt)}${_b64(digest)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algorithm, n, r, p, salt, digest = stored.split("$")
        if algorithm != "scrypt":
            return False
        expected = base64.b64decode(digest)
        candidate = hashlib.scrypt(password.encode(), salt=base64.b64decode(salt), n=int(n), r=int(r), p=int(p),
                                   dklen=len(expected), maxmem=_MAXMEM)
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(candidate, expected)


# Stored in place of a password hash for Google-only accounts: not a scrypt hash, so password sign-in always fails.
NO_PASSWORD_MARKER = "google$no-password"  # noqa: S105 - a marker, not a secret


def verify_google_id_token(credential: str, client_id: str) -> dict:
    """Verify a Google ID token (signature, audience, issuer, expiry) and return its claims."""
    import google.auth.exceptions
    from google.auth.transport import requests as google_requests
    from google.oauth2 import id_token

    class _Request(google_requests.Request):  # fetching Google's public keys must not hang a sign-in
        def __call__(self, url, method="GET", body=None, headers=None, timeout=10, **kwargs):
            return super().__call__(url, method=method, body=body, headers=headers, timeout=timeout, **kwargs)

    try:
        return id_token.verify_oauth2_token(credential, _Request(), client_id, clock_skew_in_seconds=10)
    except google.auth.exceptions.TransportError as exc:
        raise ProviderError("Google could not be reached to check your sign-in. Please try again.",
                            code="google_unreachable") from exc
    except (ValueError, google.auth.exceptions.GoogleAuthError) as exc:
        raise Unauthorized("Google sign-in could not be verified. Please try again.", code="google_invalid") from exc


def _username_base(email: str) -> str:
    base = re.sub(r"[^a-z0-9_.-]+", "-", email.split("@", 1)[0].lower()).strip("-._")[:24]
    return base if len(base) >= 3 else f"user-{base}".strip("-")


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def normalize_username(username: str) -> str:
    return (username or "").strip().lower()


def normalize_login(login: str) -> str:
    """A username or an e-mail address, in the form it is stored (both are case-insensitive)."""
    return (login or "").strip().lower()


class SignedIn(BaseModel):
    token: str
    user: User
    expires_at: str


class ConversationDetail(BaseModel):
    conversation: Conversation
    messages: list[ChatMessage]


class AccountService:
    def __init__(
        self, store: AccountStore, settings: Settings,
        google_verifier: Callable[[str, str], dict] = verify_google_id_token,
    ) -> None:
        self._store = store
        self._settings = settings
        self._verify_google = google_verifier
        self._dummy_hash = hash_password(secrets.token_hex(16))  # equalises timing for unknown usernames

    # ------------------------------------------------------------------ accounts

    def register(self, username: str, email: str, password: str, signup_code: str | None = None) -> SignedIn:
        if not self._settings.allow_signup:
            raise Forbidden("Creating new accounts is turned off on this deployment.", code="signup_disabled")
        expected = self._settings.signup_code
        if expected is not None and not hmac.compare_digest(
            (signup_code or "").encode(), expected.get_secret_value().encode()
        ):
            raise Forbidden("The sign-up code is incorrect.", code="invalid_signup_code")
        username = normalize_username(username)
        if not USERNAME_RE.match(username):
            raise ValidationError(
                "Usernames are 3–32 characters: lowercase letters, digits, '.', '-' or '_', "
                "starting with a letter or digit.", code="invalid_username")
        email = normalize_login(email)
        if len(email) > MAX_EMAIL or not EMAIL_RE.match(email):
            raise ValidationError("Please enter a valid e-mail address.", code="invalid_email")
        if not MIN_PASSWORD <= len(password or "") <= MAX_PASSWORD:
            raise ValidationError(f"Passwords must be {MIN_PASSWORD}–{MAX_PASSWORD} characters long.",
                                  code="invalid_password")
        if self._store.count_users() >= self._settings.max_users:
            raise Forbidden("This deployment has reached its account limit.", code="user_limit")
        if self._store.username_exists(username):
            raise Conflict("That username is already taken.", code="username_taken")
        if self._store.email_exists(email):
            raise Conflict("An account with this e-mail address already exists. Sign in instead.", code="email_taken")
        user = self._store.create_user(secrets.token_hex(8), username, email, hash_password(password))
        if user is None:  # lost a race with a simultaneous sign-up
            raise Conflict("That username or e-mail address is already taken.", code="account_exists")
        log.info("Created account %s", user.user_id)
        return self._start_session(user)

    def login(self, login: str, password: str) -> SignedIn:
        """Sign in with a username or e-mail address (``login``) and a password."""
        found = self._store.get_credentials(normalize_login(login))
        if found is None:
            verify_password(password or "", self._dummy_hash)
            raise Unauthorized("Incorrect e-mail/username or password.", code="invalid_credentials")
        user, stored = found
        if not verify_password(password or "", stored):
            raise Unauthorized("Incorrect e-mail/username or password.", code="invalid_credentials")
        self._store.record_login(user.user_id)
        self._store.purge_expired_sessions()
        return self._start_session(user)

    def login_with_google(self, credential: str) -> SignedIn:
        """Sign in (or sign up) with a Google ID token from Google Identity Services."""
        client_id = self._settings.google_client_id
        if not client_id:
            raise Forbidden("Google sign-in is not set up on this deployment.", code="google_disabled")
        claims = self._verify_google(credential, client_id)
        sub = str(claims.get("sub") or "")
        if not sub:
            raise Unauthorized("Google sign-in could not be verified. Please try again.", code="google_invalid")
        user = self._store.get_user_by_google_sub(sub)
        if user is None:
            user = self._create_google_user(sub, claims)
        self._store.record_login(user.user_id)
        self._store.purge_expired_sessions()
        return self._start_session(user)

    def _create_google_user(self, sub: str, claims: dict) -> User:
        email = normalize_login(str(claims.get("email") or ""))
        if not email or claims.get("email_verified") not in (True, "true"):
            raise Unauthorized("Your Google account has no verified e-mail address.", code="google_email_unverified")
        if self._store.email_exists(email):
            raise Conflict("An account with this e-mail already exists. Sign in with your e-mail and password.",
                           code="email_taken")
        if not self._settings.allow_signup:
            raise Forbidden("Creating new accounts is turned off on this deployment.", code="signup_disabled")
        if self._settings.signup_code is not None:
            raise Forbidden("New accounts need a sign-up code here. Create one with your e-mail instead.",
                            code="invalid_signup_code")
        if self._store.count_users() >= self._settings.max_users:
            raise Forbidden("This deployment has reached its account limit.", code="user_limit")
        base = _username_base(email)
        for attempt in range(6):
            username = base if attempt == 0 else f"{base[:27]}-{secrets.token_hex(2)}"
            if self._store.username_exists(username):
                continue
            user = self._store.create_user(secrets.token_hex(8), username, email, NO_PASSWORD_MARKER, google_sub=sub)
            if user is not None:
                log.info("Created account %s with Google sign-in", user.user_id)
                return user
        raise Conflict("Could not create your account. Please try again.", code="account_exists")

    def _start_session(self, user: User) -> SignedIn:
        token = secrets.token_urlsafe(32)
        expires = datetime.now(UTC) + timedelta(hours=self._settings.session_ttl_hours)
        self._store.create_session(_token_hash(token), user.user_id, expires)
        return SignedIn(token=token, user=user, expires_at=expires.isoformat(timespec="seconds"))

    def logout(self, token: str) -> None:
        if token:
            self._store.delete_session(_token_hash(token))

    def authenticate(self, token: str | None) -> User:
        user = self._store.session_user(_token_hash(token)) if token else None
        if user is None:
            raise Unauthorized("Please sign in again (your session has ended).", code="session_expired")
        return user

    # ------------------------------------------------------------------ chats

    def conversations(self, user: User) -> list[Conversation]:
        return self._store.list_conversations(user.user_id)

    def conversation(self, user: User, conv_id: str) -> ConversationDetail:
        conv = self._store.get_conversation(conv_id, user.user_id)
        if conv is None:
            raise NotFound("Chat not found.")
        return ConversationDetail(conversation=conv, messages=self._store.list_messages(conv_id, user.user_id))

    def require_conversation(self, user: User, conv_id: str) -> Conversation:
        conv = self._store.get_conversation(conv_id, user.user_id)
        if conv is None:
            raise NotFound("Chat not found.")
        return conv

    def record_answer(self, user: User, conv_id: str | None, question: str, result: dict) -> ChatMessage:
        """Append a question and its full answer to a chat, starting a new chat when ``conv_id`` is None."""
        if conv_id is None:
            title = " ".join(question.split())
            title = title if len(title) <= 80 else title[:79].rstrip() + "…"
            conv_id = self._store.create_conversation(secrets.token_hex(8), user.user_id, title).conv_id
        try:
            return self._store.add_message(conv_id, user.user_id, question, result)
        except KeyError:
            raise NotFound("Chat not found.") from None

    def delete_conversation(self, user: User, conv_id: str) -> None:
        if not self._store.delete_conversation(conv_id, user.user_id):
            raise NotFound("Chat not found.")
