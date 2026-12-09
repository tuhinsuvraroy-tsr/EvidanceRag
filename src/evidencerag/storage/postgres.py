"""PostgreSQL (Neon) implementation of the metadata repository.

* Tables live in a dedicated ``evidencerag`` schema with Row Level Security enabled and no policies
  (defence in depth): only the owner role used by this backend can read the data.
* All SQL uses bound parameters — never string formatting of user input.
* Connects through Neon's pooled endpoint (PgBouncer, transaction mode), so prepared statements are
  disabled. Autocommit avoids BEGIN/COMMIT round trips for single statements; multi-statement writes
  use explicit ``conn.transaction()`` blocks.
* Accounts (users, sessions, conversations, messages) live in the same schema; see ``accounts.py``.
  Every document has an ``owner_id``; a file's SHA-256 is unique per owner, not globally.
* Neon's free compute scales to zero after 5 idle minutes and wakes on the next query. The pool keeps
  no connections while idle and validates each connection before use, so a suspended compute never
  surfaces as an error.
"""

from __future__ import annotations

import json
import logging

import numpy as np
from psycopg import sql
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from evidencerag.models import (
    ChunkDraft,
    ChunkRecord,
    DocumentRecord,
    ExtractedDocument,
    StoredPage,
    make_chunk_id,
)

log = logging.getLogger(__name__)

_DDL = """
CREATE SCHEMA IF NOT EXISTS evidencerag;

CREATE TABLE IF NOT EXISTS evidencerag.users (
    user_id       text PRIMARY KEY,
    username      text NOT NULL UNIQUE,
    email         text,
    password_hash text NOT NULL,
    created_at    timestamptz NOT NULL DEFAULT now(),
    last_login_at timestamptz
);

CREATE TABLE IF NOT EXISTS evidencerag.sessions (
    token_hash text PRIMARY KEY,
    user_id    text NOT NULL REFERENCES evidencerag.users (user_id) ON DELETE CASCADE,
    created_at timestamptz NOT NULL DEFAULT now(),
    expires_at timestamptz NOT NULL
);
ALTER TABLE evidencerag.users ADD COLUMN IF NOT EXISTS email text;
CREATE UNIQUE INDEX IF NOT EXISTS users_email_idx ON evidencerag.users (email);
ALTER TABLE evidencerag.users ADD COLUMN IF NOT EXISTS google_sub text;
CREATE UNIQUE INDEX IF NOT EXISTS users_google_sub_idx ON evidencerag.users (google_sub);

CREATE INDEX IF NOT EXISTS sessions_user_idx ON evidencerag.sessions (user_id);

CREATE TABLE IF NOT EXISTS evidencerag.conversations (
    conv_id    text PRIMARY KEY,
    user_id    text NOT NULL REFERENCES evidencerag.users (user_id) ON DELETE CASCADE,
    title      text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS conversations_user_idx ON evidencerag.conversations (user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS evidencerag.messages (
    message_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    conv_id    text NOT NULL REFERENCES evidencerag.conversations (conv_id) ON DELETE CASCADE,
    question   text NOT NULL,
    result     jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS messages_conv_idx ON evidencerag.messages (conv_id, message_id);

CREATE TABLE IF NOT EXISTS evidencerag.documents (
    doc_id                text PRIMARY KEY,
    collection            text NOT NULL,
    owner_id              text REFERENCES evidencerag.users (user_id),
    filename              text NOT NULL,
    sha256                text NOT NULL,
    size_bytes            bigint NOT NULL,
    page_count            integer,
    title                 text,
    author                text,
    status                text NOT NULL CHECK (status IN ('pending','processing','ready','failed','deleting')),
    error_code            text,
    error_message         text,
    warnings              jsonb NOT NULL DEFAULT '[]'::jsonb,
    n_chunks              integer NOT NULL DEFAULT 0,
    text_chars            integer NOT NULL DEFAULT 0,
    chunk_config          jsonb,
    embedding_fingerprint text,
    timings               jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at            timestamptz NOT NULL DEFAULT now(),
    updated_at            timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS documents_collection_idx ON evidencerag.documents (collection);

-- Migration for databases created before user accounts existed (all statements are idempotent).
ALTER TABLE evidencerag.documents ADD COLUMN IF NOT EXISTS owner_id text REFERENCES evidencerag.users (user_id);
ALTER TABLE evidencerag.documents DROP CONSTRAINT IF EXISTS documents_sha256_key;
CREATE UNIQUE INDEX IF NOT EXISTS documents_owner_sha_idx ON evidencerag.documents (coalesce(owner_id, ''), sha256);
CREATE INDEX IF NOT EXISTS documents_owner_idx ON evidencerag.documents (owner_id, collection);

CREATE TABLE IF NOT EXISTS evidencerag.files (
    doc_id text PRIMARY KEY REFERENCES evidencerag.documents (doc_id) ON DELETE CASCADE,
    pdf    bytea NOT NULL
);

CREATE TABLE IF NOT EXISTS evidencerag.pages (
    doc_id      text NOT NULL REFERENCES evidencerag.documents (doc_id) ON DELETE CASCADE,
    page_number integer NOT NULL,
    page_label  text NOT NULL DEFAULT '',
    char_start  integer NOT NULL,
    char_end    integer NOT NULL,
    has_text    boolean NOT NULL,
    layout      text NOT NULL,
    text        text NOT NULL,
    PRIMARY KEY (doc_id, page_number)
);

CREATE TABLE IF NOT EXISTS evidencerag.chunks (
    chunk_id   text PRIMARY KEY,
    doc_id     text NOT NULL REFERENCES evidencerag.documents (doc_id) ON DELETE CASCADE,
    ordinal    integer NOT NULL,
    char_start integer NOT NULL,
    char_end   integer NOT NULL,
    page_start integer NOT NULL,
    page_end   integer NOT NULL,
    section    text,
    n_tokens   integer NOT NULL,
    text       text NOT NULL,
    embedding  bytea NOT NULL,
    UNIQUE (doc_id, ordinal)
);
CREATE INDEX IF NOT EXISTS chunks_doc_idx ON evidencerag.chunks (doc_id);

ALTER TABLE evidencerag.documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE evidencerag.files     ENABLE ROW LEVEL SECURITY;
ALTER TABLE evidencerag.pages     ENABLE ROW LEVEL SECURITY;
ALTER TABLE evidencerag.chunks    ENABLE ROW LEVEL SECURITY;
ALTER TABLE evidencerag.users         ENABLE ROW LEVEL SECURITY;
ALTER TABLE evidencerag.sessions      ENABLE ROW LEVEL SECURITY;
ALTER TABLE evidencerag.conversations ENABLE ROW LEVEL SECURITY;
ALTER TABLE evidencerag.messages      ENABLE ROW LEVEL SECURITY;
"""

_UPDATABLE = {
    "status",
    "error_code",
    "error_message",
    "warnings",
    "n_chunks",
    "text_chars",
    "chunk_config",
    "embedding_fingerprint",
    "timings",
    "page_count",
    "title",
    "author",
}
_JSON_FIELDS = {"warnings", "chunk_config", "timings"}
_DOC_SELECT = (
    "SELECT doc_id, collection, owner_id, filename, sha256, size_bytes, page_count, title, author, status, "
    "error_code, error_message, warnings, n_chunks, text_chars, chunk_config, "
    "embedding_fingerprint, timings, created_at, updated_at FROM evidencerag.documents "
)


def _to_record(row: dict) -> DocumentRecord:
    row = dict(row)
    row["created_at"] = row["created_at"].isoformat(timespec="seconds")
    row["updated_at"] = row["updated_at"].isoformat(timespec="seconds")
    return DocumentRecord(**row)


class PostgresRepository:
    def __init__(self, conninfo: str, *, min_size: int = 0, max_size: int = 4) -> None:
        self._pool = ConnectionPool(
            conninfo,
            min_size=min_size,
            max_size=max_size,
            kwargs={"prepare_threshold": None, "row_factory": dict_row, "autocommit": True},
            # Validate a connection before handing it out: after the app sleeps, the network blips or Neon's
            # compute scales to zero, pooled connections may be dead — reconnect instead of failing.
            check=ConnectionPool.check_connection,
            max_idle=120,  # close idle connections so an idle app holds nothing open on the database
            timeout=15,  # seconds to wait for a connection before raising PoolTimeout
            open=True,
            name="evidencerag",
        )

    def close(self) -> None:
        self._pool.close()

    def account_store(self):
        from evidencerag.storage.accounts import PostgresAccountStore

        return PostgresAccountStore(self._pool)

    def init_schema(self) -> None:
        with self._pool.connection() as conn:
            conn.execute(_DDL)  # constant DDL, no user input

    # ------------------------------------------------------------------ documents

    def create_document(self, record: DocumentRecord, pdf_bytes: bytes) -> None:
        with self._pool.connection() as conn, conn.transaction():
            conn.execute(
                """INSERT INTO evidencerag.documents
                    (doc_id, collection, owner_id, filename, sha256, size_bytes, page_count, title, author,
                     status, warnings, chunk_config, timings)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                (
                    record.doc_id,
                    record.collection,
                    record.owner_id,
                    record.filename,
                    record.sha256,
                    record.size_bytes,
                    record.page_count,
                    record.title,
                    record.author,
                    record.status,
                    Jsonb(record.warnings),
                    Jsonb(record.chunk_config),
                    Jsonb(record.timings),
                ),
            )
            conn.execute("INSERT INTO evidencerag.files (doc_id, pdf) VALUES (%s, %s)", (record.doc_id, pdf_bytes))

    def get_document(self, doc_id: str) -> DocumentRecord | None:
        with self._pool.connection() as conn:
            row = conn.execute(_DOC_SELECT + "WHERE doc_id=%s", (doc_id,)).fetchone()
        return _to_record(row) if row else None

    def find_by_sha(self, sha256: str, owner_id: str | None = None) -> DocumentRecord | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                _DOC_SELECT + "WHERE sha256=%s AND owner_id IS NOT DISTINCT FROM %s", (sha256, owner_id)
            ).fetchone()
        return _to_record(row) if row else None

    def list_documents(self, collection: str | None = None, owner_id: str | None = None) -> list[DocumentRecord]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                _DOC_SELECT
                + "WHERE (%(collection)s::text IS NULL OR collection = %(collection)s::text) "
                "AND (%(owner)s::text IS NULL OR owner_id = %(owner)s::text) ORDER BY created_at DESC",
                {"collection": collection, "owner": owner_id},
            ).fetchall()
        return [_to_record(r) for r in rows]

    def count_documents(self, owner_id: str | None = None) -> int:
        with self._pool.connection() as conn:
            return conn.execute(
                "SELECT count(*) AS n FROM evidencerag.documents WHERE (%(owner)s::text IS NULL OR owner_id = %(owner)s::text)",
                {"owner": owner_id},
            ).fetchone()["n"]

    def update_document(self, doc_id: str, **fields) -> None:
        unknown = set(fields) - _UPDATABLE
        if unknown:
            raise ValueError(f"cannot update fields {sorted(unknown)}")
        if not fields:
            return
        names = sorted(fields)
        # Column identifiers come from the fixed whitelist above and are quoted by psycopg.sql.
        assignments = sql.SQL(", ").join(
            sql.SQL("{} = {}").format(sql.Identifier(name), sql.Placeholder()) for name in names
        )
        statement = sql.SQL("UPDATE evidencerag.documents SET {}, updated_at = now() WHERE doc_id = %s").format(
            assignments
        )
        values = [Jsonb(fields[n]) if n in _JSON_FIELDS else fields[n] for n in names]
        with self._pool.connection() as conn:
            conn.execute(statement, (*values, doc_id))

    # ------------------------------------------------------------------ pages / chunks

    def save_pages(self, doc_id: str, extracted: ExtractedDocument) -> None:
        rows = [
            (
                doc_id,
                p.page_number,
                p.page_label,
                p.char_start,
                p.char_end,
                p.has_text,
                p.layout,
                extracted.text[p.char_start : p.char_end],
            )
            for p in extracted.pages
        ]
        with self._pool.connection() as conn, conn.transaction():
            conn.execute("DELETE FROM evidencerag.pages WHERE doc_id=%s", (doc_id,))
            with conn.cursor() as cur:
                cur.executemany(
                    """INSERT INTO evidencerag.pages
                        (doc_id, page_number, page_label, char_start, char_end, has_text, layout, text)
                        VALUES (%s,%s,%s,%s,%s,%s,%s,%s)""",
                    rows,
                )

    def replace_chunks(self, doc_id: str, drafts: list[ChunkDraft], embeddings: np.ndarray) -> list[ChunkRecord]:
        records = [
            ChunkRecord(chunk_id=make_chunk_id(doc_id, d.ordinal), doc_id=doc_id, **d.model_dump()) for d in drafts
        ]
        rows = [
            (
                r.chunk_id,
                doc_id,
                r.ordinal,
                r.char_start,
                r.char_end,
                r.page_start,
                r.page_end,
                r.section,
                r.n_tokens,
                r.text,
                np.asarray(v, dtype=np.float32).tobytes(),
            )
            for r, v in zip(records, embeddings, strict=True)
        ]
        with self._pool.connection() as conn, conn.transaction():
            conn.execute("DELETE FROM evidencerag.chunks WHERE doc_id=%s", (doc_id,))
            with conn.cursor() as cur:
                cur.executemany(
                    """INSERT INTO evidencerag.chunks
                        (chunk_id, doc_id, ordinal, char_start, char_end, page_start, page_end, section,
                         n_tokens, text, embedding)
                        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                    rows,
                )
        return records

    def get_chunks(self, chunk_ids: list[str]) -> dict[str, ChunkRecord]:
        if not chunk_ids:
            return {}
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT chunk_id, doc_id, ordinal, char_start, char_end, page_start, page_end, section, n_tokens, text FROM evidencerag.chunks WHERE chunk_id = ANY(%s)",
                (list(chunk_ids),),
            ).fetchall()
        return {r["chunk_id"]: ChunkRecord(**r) for r in rows}

    def list_chunks(
        self, *, doc_ids: list[str] | None = None, collection: str | None = None, owner_id: str | None = None
    ) -> list[ChunkRecord]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                """SELECT c.chunk_id, c.doc_id, c.ordinal, c.char_start, c.char_end, c.page_start, c.page_end,
                          c.section, c.n_tokens, c.text
                   FROM evidencerag.chunks c JOIN evidencerag.documents d USING (doc_id)
                   WHERE d.status = 'ready'
                     AND (%(doc_ids)s::text[] IS NULL OR c.doc_id = ANY(%(doc_ids)s::text[]))
                     AND (%(collection)s::text IS NULL OR d.collection = %(collection)s::text)
                     AND (%(owner)s::text IS NULL OR d.owner_id = %(owner)s::text)
                   ORDER BY c.doc_id, c.ordinal""",
                {"doc_ids": list(doc_ids) if doc_ids is not None else None, "collection": collection,
                 "owner": owner_id},
            ).fetchall()
        return [ChunkRecord(**r) for r in rows]

    def get_embeddings(self, doc_id: str) -> tuple[list[str], np.ndarray]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT chunk_id, embedding FROM evidencerag.chunks WHERE doc_id=%s ORDER BY chunk_id", (doc_id,)
            ).fetchall()
        if not rows:
            return [], np.zeros((0, 0), dtype=np.float32)
        return [r["chunk_id"] for r in rows], np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])

    def get_pages(self, doc_id: str) -> list[StoredPage]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                """SELECT doc_id, page_number, page_label, char_start, char_end, has_text, layout, text
                    FROM evidencerag.pages WHERE doc_id=%s ORDER BY page_number""",
                (doc_id,),
            ).fetchall()
        return [StoredPage(**r) for r in rows]

    def get_pdf(self, doc_id: str) -> bytes | None:
        with self._pool.connection() as conn:
            row = conn.execute("SELECT pdf FROM evidencerag.files WHERE doc_id=%s", (doc_id,)).fetchone()
        return bytes(row["pdf"]) if row else None

    def delete_document(self, doc_id: str) -> None:
        with self._pool.connection() as conn:
            conn.execute("DELETE FROM evidencerag.documents WHERE doc_id=%s", (doc_id,))  # cascades

    def list_collections(self, owner_id: str | None = None) -> dict[str, int]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT collection, count(*) AS n FROM evidencerag.documents "
                "WHERE (%(owner)s::text IS NULL OR owner_id = %(owner)s::text) GROUP BY collection ORDER BY collection",
                {"owner": owner_id},
            ).fetchall()
        return {r["collection"]: r["n"] for r in rows}

    def assign_unowned(self, owner_id: str) -> int:
        """Give documents uploaded before accounts existed to ``owner_id`` (skips files they already have)."""
        with self._pool.connection() as conn:
            return conn.execute(
                """UPDATE evidencerag.documents d SET owner_id = %(owner)s, updated_at = now()
                   WHERE d.owner_id IS NULL AND NOT EXISTS (
                       SELECT 1 FROM evidencerag.documents x WHERE x.owner_id = %(owner)s AND x.sha256 = d.sha256)""",
                {"owner": owner_id},
            ).rowcount

    def total_stored_bytes(self) -> int:
        """Approximate bytes this app stores: original PDFs + page text + chunks + embeddings + chat history."""
        with self._pool.connection() as conn:
            row = conn.execute(
                """SELECT
                     (SELECT coalesce(sum(octet_length(pdf)), 0) FROM evidencerag.files)
                   + (SELECT coalesce(sum(octet_length(text)), 0) FROM evidencerag.pages)
                   + (SELECT coalesce(sum(octet_length(text) + octet_length(embedding)), 0) FROM evidencerag.chunks)
                   + (SELECT coalesce(sum(pg_column_size(result)), 0) FROM evidencerag.messages)
                   AS n"""
            ).fetchone()
        return int(row["n"])

    def data_version(self) -> str:
        with self._pool.connection() as conn:
            row = conn.execute("SELECT count(*) AS n, max(updated_at) AS t FROM evidencerag.documents").fetchone()
        return json.dumps([row["n"], str(row["t"])])
