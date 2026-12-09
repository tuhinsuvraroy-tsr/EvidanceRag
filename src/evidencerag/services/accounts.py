"""User accounts: sign-up, sign-in, sessions, and per-user chat history.

Security choices (see SECURITY notes in the README):
* Passwords are hashed with scrypt (memory-hard, Python standard library) and a random 16-byte salt.
  Hash parameters are stored with each hash so they can be raised later without breaking old accounts.
* Sign-in returns a random 256-bit session token. Only its SHA-256 is stored, so a database leak does
  not expose usable tokens. Tokens expire after ``session_ttl_hours``; signing out deletes them.
* Users sign up with a username, an e-mail address and a password, and sign in with either the username or
  the e-mail address. E-mail addresses are stored lower-cased and never logged.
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
from datetime import UTC, datetime, timedelta

from pydantic import BaseModel

from evidencerag.config import Settings
from evidencerag.errors import Conflict, Forbidden, NotFound, Unauthorized, ValidationError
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
    def __init__(self, store: AccountStore, settings: Settings) -> None:
        self._store = store
        self._settings = settings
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
