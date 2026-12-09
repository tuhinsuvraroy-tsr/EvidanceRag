"""Account storage: users, sign-in sessions, conversations and their messages.

Stored in the same Postgres database as the documents (tables are created by ``PostgresRepository``).
Only password *hashes* and session-token *hashes* are stored; a leaked table cannot be used to sign in.
Every conversation query is filtered by ``user_id``, so one user can never read another user's chats.
"""

from __future__ import annotations

import itertools
import threading
from datetime import UTC, datetime
from typing import Protocol

from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from evidencerag.models import ChatMessage, Conversation, User


def _iso(value: datetime) -> str:
    return value.isoformat(timespec="seconds")


class AccountStore(Protocol):
    def count_users(self) -> int: ...
    def create_user(
        self, user_id: str, username: str, email: str, password_hash: str, google_sub: str | None = None
    ) -> User | None: ...
    def get_user_by_google_sub(self, google_sub: str) -> User | None: ...
    def username_exists(self, username: str) -> bool: ...
    def email_exists(self, email: str) -> bool: ...
    def get_credentials(self, login: str) -> tuple[User, str] | None: ...  # login = username or e-mail
    def record_login(self, user_id: str) -> None: ...
    def create_session(self, token_hash: str, user_id: str, expires_at: datetime) -> None: ...
    def session_user(self, token_hash: str) -> User | None: ...
    def delete_session(self, token_hash: str) -> None: ...
    def purge_expired_sessions(self) -> int: ...
    def create_conversation(self, conv_id: str, user_id: str, title: str) -> Conversation: ...
    def list_conversations(self, user_id: str, limit: int = 50) -> list[Conversation]: ...
    def get_conversation(self, conv_id: str, user_id: str) -> Conversation | None: ...
    def add_message(self, conv_id: str, user_id: str, question: str, result: dict) -> ChatMessage: ...
    def list_messages(self, conv_id: str, user_id: str) -> list[ChatMessage]: ...
    def delete_conversation(self, conv_id: str, user_id: str) -> bool: ...


# --------------------------------------------------------------------------- in-memory (tests / offline)


class InMemoryAccountStore:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._users: dict[str, tuple[User, str]] = {}  # username -> (user, password_hash)
        self._google: dict[str, str] = {}  # google_sub -> username
        self._sessions: dict[str, tuple[str, datetime]] = {}  # token_hash -> (user_id, expires_at)
        self._convs: dict[str, tuple[str, Conversation]] = {}  # conv_id -> (user_id, conversation)
        self._messages: dict[str, list[ChatMessage]] = {}
        self._ids = itertools.count(1)

    def _user_by_id(self, user_id: str) -> User | None:
        return next((u for u, _ in self._users.values() if u.user_id == user_id), None)

    def count_users(self) -> int:
        with self._lock:
            return len(self._users)

    def create_user(
        self, user_id: str, username: str, email: str, password_hash: str, google_sub: str | None = None
    ) -> User | None:
        with self._lock:
            if self.username_exists(username) or self.email_exists(email) or (google_sub and google_sub in self._google):
                return None
            user = User(user_id=user_id, username=username, email=email, created_at=_iso(datetime.now(UTC)))
            self._users[username] = (user, password_hash)
            if google_sub:
                self._google[google_sub] = username
            return user

    def get_user_by_google_sub(self, google_sub: str) -> User | None:
        with self._lock:
            username = self._google.get(google_sub)
            return self._users[username][0] if username else None

    def username_exists(self, username: str) -> bool:
        with self._lock:
            return username in self._users

    def email_exists(self, email: str) -> bool:
        with self._lock:
            return any(u.email == email for u, _ in self._users.values())

    def get_credentials(self, login: str) -> tuple[User, str] | None:
        with self._lock:
            if "@" in login:
                return next(((u, h) for u, h in self._users.values() if u.email == login), None)
            return self._users.get(login)

    def record_login(self, user_id: str) -> None:
        return None

    def create_session(self, token_hash: str, user_id: str, expires_at: datetime) -> None:
        with self._lock:
            self._sessions[token_hash] = (user_id, expires_at)

    def session_user(self, token_hash: str) -> User | None:
        with self._lock:
            entry = self._sessions.get(token_hash)
            if entry is None or entry[1] <= datetime.now(UTC):
                return None
            return self._user_by_id(entry[0])

    def delete_session(self, token_hash: str) -> None:
        with self._lock:
            self._sessions.pop(token_hash, None)

    def purge_expired_sessions(self) -> int:
        with self._lock:
            now = datetime.now(UTC)
            expired = [h for h, (_, exp) in self._sessions.items() if exp <= now]
            for h in expired:
                del self._sessions[h]
            return len(expired)

    def create_conversation(self, conv_id: str, user_id: str, title: str) -> Conversation:
        with self._lock:
            now = _iso(datetime.now(UTC))
            conv = Conversation(conv_id=conv_id, title=title, created_at=now, updated_at=now)
            self._convs[conv_id] = (user_id, conv)
            self._messages[conv_id] = []
            return conv.model_copy()

    def list_conversations(self, user_id: str, limit: int = 50) -> list[Conversation]:
        with self._lock:
            convs = [
                c.model_copy(update={"n_messages": len(self._messages[c.conv_id])})
                for owner, c in self._convs.values() if owner == user_id
            ]
            return sorted(convs, key=lambda c: (c.updated_at, c.created_at), reverse=True)[:limit]

    def get_conversation(self, conv_id: str, user_id: str) -> Conversation | None:
        with self._lock:
            entry = self._convs.get(conv_id)
            if entry is None or entry[0] != user_id:
                return None
            return entry[1].model_copy(update={"n_messages": len(self._messages[conv_id])})

    def add_message(self, conv_id: str, user_id: str, question: str, result: dict) -> ChatMessage:
        with self._lock:
            owner, conv = self._convs[conv_id]
            if owner != user_id:
                raise KeyError(conv_id)
            now = _iso(datetime.now(UTC))
            message = ChatMessage(message_id=next(self._ids), conv_id=conv_id, question=question,
                                  result=result, created_at=now)
            self._messages[conv_id].append(message)
            self._convs[conv_id] = (owner, conv.model_copy(update={"updated_at": now}))
            return message.model_copy(deep=True)

    def list_messages(self, conv_id: str, user_id: str) -> list[ChatMessage]:
        with self._lock:
            if self.get_conversation(conv_id, user_id) is None:
                return []
            return [m.model_copy(deep=True) for m in self._messages[conv_id]]

    def delete_conversation(self, conv_id: str, user_id: str) -> bool:
        with self._lock:
            if self.get_conversation(conv_id, user_id) is None:
                return False
            del self._convs[conv_id]
            del self._messages[conv_id]
            return True


# --------------------------------------------------------------------------- Postgres


def _user(row: dict) -> User:
    return User(user_id=row["user_id"], username=row["username"], email=row["email"],
                created_at=_iso(row["created_at"]))


def _conversation(row: dict) -> Conversation:
    return Conversation(conv_id=row["conv_id"], title=row["title"], created_at=_iso(row["created_at"]),
                        updated_at=_iso(row["updated_at"]), n_messages=row["n_messages"])


class PostgresAccountStore:
    """Uses the repository's connection pool (autocommit; multi-statement writes use transactions)."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def count_users(self) -> int:
        with self._pool.connection() as conn:
            return conn.execute("SELECT count(*) AS n FROM evidencerag.users").fetchone()["n"]

    def create_user(
        self, user_id: str, username: str, email: str, password_hash: str, google_sub: str | None = None
    ) -> User | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                """INSERT INTO evidencerag.users (user_id, username, email, password_hash, google_sub)
                   VALUES (%s, %s, %s, %s, %s)
                   ON CONFLICT DO NOTHING RETURNING user_id, username, email, created_at""",
                (user_id, username, email, password_hash, google_sub),
            ).fetchone()
        return _user(row) if row else None

    def get_user_by_google_sub(self, google_sub: str) -> User | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                "SELECT user_id, username, email, created_at FROM evidencerag.users WHERE google_sub=%s", (google_sub,)
            ).fetchone()
        return _user(row) if row else None

    def username_exists(self, username: str) -> bool:
        with self._pool.connection() as conn:
            return conn.execute("SELECT 1 FROM evidencerag.users WHERE username=%s", (username,)).fetchone() is not None

    def email_exists(self, email: str) -> bool:
        with self._pool.connection() as conn:
            return conn.execute("SELECT 1 FROM evidencerag.users WHERE email=%s", (email,)).fetchone() is not None

    def get_credentials(self, login: str) -> tuple[User, str] | None:
        column = "email" if "@" in login else "username"
        query = {
            "email": "SELECT user_id, username, email, created_at, password_hash FROM evidencerag.users WHERE email=%s",
            "username": "SELECT user_id, username, email, created_at, password_hash FROM evidencerag.users "
                        "WHERE username=%s",
        }[column]
        with self._pool.connection() as conn:
            row = conn.execute(query, (login,)).fetchone()
        return (_user(row), row["password_hash"]) if row else None

    def record_login(self, user_id: str) -> None:
        with self._pool.connection() as conn:
            conn.execute("UPDATE evidencerag.users SET last_login_at = now() WHERE user_id=%s", (user_id,))

    def create_session(self, token_hash: str, user_id: str, expires_at: datetime) -> None:
        with self._pool.connection() as conn:
            conn.execute(
                "INSERT INTO evidencerag.sessions (token_hash, user_id, expires_at) VALUES (%s, %s, %s)",
                (token_hash, user_id, expires_at),
            )

    def session_user(self, token_hash: str) -> User | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                """SELECT u.user_id, u.username, u.email, u.created_at
                   FROM evidencerag.sessions s JOIN evidencerag.users u USING (user_id)
                   WHERE s.token_hash=%s AND s.expires_at > now()""",
                (token_hash,),
            ).fetchone()
        return _user(row) if row else None

    def delete_session(self, token_hash: str) -> None:
        with self._pool.connection() as conn:
            conn.execute("DELETE FROM evidencerag.sessions WHERE token_hash=%s", (token_hash,))

    def purge_expired_sessions(self) -> int:
        with self._pool.connection() as conn:
            return conn.execute("DELETE FROM evidencerag.sessions WHERE expires_at <= now()").rowcount

    def create_conversation(self, conv_id: str, user_id: str, title: str) -> Conversation:
        with self._pool.connection() as conn:
            row = conn.execute(
                """INSERT INTO evidencerag.conversations (conv_id, user_id, title) VALUES (%s, %s, %s)
                   RETURNING conv_id, title, created_at, updated_at, 0 AS n_messages""",
                (conv_id, user_id, title),
            ).fetchone()
        return _conversation(row)

    def list_conversations(self, user_id: str, limit: int = 50) -> list[Conversation]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                """SELECT c.conv_id, c.title, c.created_at, c.updated_at,
                          (SELECT count(*) FROM evidencerag.messages m WHERE m.conv_id = c.conv_id) AS n_messages
                   FROM evidencerag.conversations c WHERE c.user_id=%s
                   ORDER BY c.updated_at DESC, c.created_at DESC LIMIT %s""",
                (user_id, limit),
            ).fetchall()
        return [_conversation(r) for r in rows]

    def get_conversation(self, conv_id: str, user_id: str) -> Conversation | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                """SELECT c.conv_id, c.title, c.created_at, c.updated_at,
                          (SELECT count(*) FROM evidencerag.messages m WHERE m.conv_id = c.conv_id) AS n_messages
                   FROM evidencerag.conversations c WHERE c.conv_id=%s AND c.user_id=%s""",
                (conv_id, user_id),
            ).fetchone()
        return _conversation(row) if row else None

    def add_message(self, conv_id: str, user_id: str, question: str, result: dict) -> ChatMessage:
        with self._pool.connection() as conn, conn.transaction():
            touched = conn.execute(
                "UPDATE evidencerag.conversations SET updated_at = now() WHERE conv_id=%s AND user_id=%s",
                (conv_id, user_id),
            ).rowcount
            if touched != 1:
                raise KeyError(conv_id)
            row = conn.execute(
                """INSERT INTO evidencerag.messages (conv_id, question, result) VALUES (%s, %s, %s)
                   RETURNING message_id, conv_id, question, result, created_at""",
                (conv_id, question, Jsonb(result)),
            ).fetchone()
        return ChatMessage(message_id=row["message_id"], conv_id=row["conv_id"], question=row["question"],
                           result=row["result"], created_at=_iso(row["created_at"]))

    def list_messages(self, conv_id: str, user_id: str) -> list[ChatMessage]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                """SELECT m.message_id, m.conv_id, m.question, m.result, m.created_at
                   FROM evidencerag.messages m JOIN evidencerag.conversations c USING (conv_id)
                   WHERE m.conv_id=%s AND c.user_id=%s ORDER BY m.message_id""",
                (conv_id, user_id),
            ).fetchall()
        return [ChatMessage(message_id=r["message_id"], conv_id=r["conv_id"], question=r["question"],
                            result=r["result"], created_at=_iso(r["created_at"])) for r in rows]

    def delete_conversation(self, conv_id: str, user_id: str) -> bool:
        with self._pool.connection() as conn:  # messages cascade
            return conn.execute(
                "DELETE FROM evidencerag.conversations WHERE conv_id=%s AND user_id=%s", (conv_id, user_id)
            ).rowcount == 1
