"""FastAPI application. Endpoint functions only translate HTTP ↔ services; no RAG logic lives here.

Run:  uvicorn evidencerag.api.main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import psycopg
from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi import Path as PathParam
from fastapi.responses import JSONResponse, Response
from psycopg_pool import PoolTimeout

from evidencerag import __version__
from evidencerag.api.schemas import (
    AskResponse,
    GoogleLoginRequest,
    LoginRequest,
    PageResponse,
    QueryRequest,
    RegisterRequest,
    UploadItemResult,
    UploadResponse,
)
from evidencerag.api.security import SESSION_HEADER, RateLimiter, check_token, client_key
from evidencerag.config import Settings, get_settings
from evidencerag.errors import EvidenceRAGError, NotFound, ServiceUnavailable
from evidencerag.logging_setup import configure_logging, request_id_var
from evidencerag.models import Conversation, DocumentRecord, RetrievalResult, User
from evidencerag.services.accounts import ConversationDetail, SignedIn, normalize_login
from evidencerag.services.container import AppServices, build_services
from evidencerag.services.documents import ConsistencyReport

log = logging.getLogger(__name__)
DOC_ID = Annotated[str, PathParam(pattern=r"^[0-9a-f]{16}$")]
CONV_ID = Annotated[str, PathParam(pattern=r"^[0-9a-f]{16}$")]
RUN_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,120}$")
RESULTS_DIR = Path("evaluation/results")


def create_app(services: AppServices | None = None, settings: Settings | None = None) -> FastAPI:
    settings = settings or (services.settings if services else get_settings())
    configure_logging(settings.log_level)
    state: dict = {"services": services, "consistency": None, "processing_lock": threading.Lock(),
                   "startup_error": None, "last_attempt": 0.0, "start_lock": threading.Lock()}
    ask_limiter = RateLimiter(limit=20, window_s=60)
    upload_limiter = RateLimiter(limit=10, window_s=300)
    auth_limiter = RateLimiter(limit=10, window_s=300)  # sign-in / sign-up attempts per client
    login_limiter = RateLimiter(limit=10, window_s=300)  # sign-in attempts per username (password guessing)

    def start_services() -> AppServices | None:
        """Build the services; on failure keep the API up and report the problem instead of exiting.

        A crash here would take the whole site down (the container stops, the host shows 502). Instead every
        data endpoint answers 503 with the reason, and the build is retried at most every 30 s (e.g. once a
        sleeping database wakes up or a missing setting is added and the service restarted).
        """
        with state["start_lock"]:
            if state["services"] is not None:
                return state["services"]
            if time.monotonic() - state["last_attempt"] < 30 and state["last_attempt"]:
                return None
            state["last_attempt"] = time.monotonic()
            try:
                services = build_services(settings)
            except Exception as exc:  # noqa: BLE001 - reported to the user and the log, never re-raised
                message = exc.message if isinstance(exc, EvidenceRAGError) else f"{type(exc).__name__}"
                state["startup_error"] = message
                log.error("Services could not start: %s (API stays up and answers 503)", message)
                return None
            state["services"], state["startup_error"] = services, None
        try:
            state["consistency"] = services.documents.reconcile(startup=True)
            log.info("Start-up consistency check: %s", state["consistency"].model_dump(exclude={"checked_at"}))
        except Exception:
            log.exception("Start-up consistency check failed")
        return services

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        start_services()
        yield
        if state["services"] is not None:
            state["services"].close()

    app = FastAPI(
        title="EvidenceRAG API",
        version=__version__,
        description="Evidence-grounded question answering over uploaded PDFs.",
        lifespan=lifespan,
    )

    def svc() -> AppServices:
        services = state["services"] or start_services()
        if services is None:
            raise ServiceUnavailable(
                f"The server is not fully started: {state['startup_error'] or 'services unavailable'}. "
                "The site owner needs to fix this; please try again later."
            )
        return services

    token = settings.api_token.get_secret_value() if settings.api_token else None

    def auth(request: Request) -> None:
        check_token(request, token)

    def current_user(request: Request) -> User:
        """Service token (UI ↔ API) plus the end user's session token. Every data endpoint uses this."""
        check_token(request, token)
        return svc().accounts.authenticate(request.headers.get(SESSION_HEADER))

    def owned(doc_id: str, user: User) -> DocumentRecord:
        doc = svc().documents.get(doc_id)
        if doc.owner_id != user.user_id:  # same answer as a missing document: never reveal others' ids
            raise NotFound("Document not found.")
        return doc

    def consistency_summary(report: ConsistencyReport | None) -> dict | None:
        # Counts only: the per-document lists name other users' documents.
        if report is None:
            return None
        return {
            "consistent": report.consistent,
            "checked_at": report.checked_at,
            "interrupted_marked_failed": len(report.interrupted_marked_failed),
            "embedding_model_changed": len(report.embedding_model_changed),
            "deletions_completed": len(report.deletions_completed),
            "orphan_vectors_deleted": report.orphan_vectors_deleted,
            "documents_reindexed": len(report.documents_reindexed),
        }

    # ------------------------------------------------------------------ middleware / errors

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        request_id_var.set(rid)
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["x-request-id"] = rid
        log.info("%s %s -> %d (%.0f ms)", request.method, request.url.path, response.status_code,
                 (time.perf_counter() - started) * 1000)
        return response

    @app.exception_handler(EvidenceRAGError)
    async def domain_error(_: Request, exc: EvidenceRAGError) -> JSONResponse:
        return JSONResponse(status_code=exc.http_status, content={"error": {"code": exc.code, "message": exc.message}})

    @app.exception_handler(psycopg.OperationalError)
    @app.exception_handler(PoolTimeout)
    async def database_unavailable(_: Request, exc: Exception) -> JSONResponse:
        log.error("Database unavailable: %s", type(exc).__name__)
        return JSONResponse(status_code=503, content={"error": {
            "code": "database_unavailable",
            "message": "The database is unreachable right now. Please retry in a few seconds. If this persists, "
                       "the database's free monthly compute or transfer allowance may be used up.",
        }})

    @app.exception_handler(HTTPException)
    async def http_error(_: Request, exc: HTTPException) -> JSONResponse:
        detail = exc.detail if isinstance(exc.detail, dict) else {"code": "http_error", "message": str(exc.detail)}
        return JSONResponse(status_code=exc.status_code, content={"error": detail}, headers=exc.headers)

    # ------------------------------------------------------------------ health / system

    @app.get("/api/health")
    def health() -> dict:
        if state["services"] is None:
            return {"status": "degraded", "version": __version__, "problem": state["startup_error"]}
        return {"status": "ok", "version": __version__}

    # ------------------------------------------------------------------ accounts

    @app.post("/api/auth/register", status_code=201, dependencies=[Depends(auth)])
    def register(body: RegisterRequest, request: Request) -> SignedIn:
        auth_limiter.check(client_key(request))
        return svc().accounts.register(body.username, body.email, body.password, body.signup_code)

    @app.post("/api/auth/login", dependencies=[Depends(auth)])
    def login(body: LoginRequest, request: Request) -> SignedIn:
        auth_limiter.check(client_key(request))
        login_limiter.check(f"login:{normalize_login(body.login)}")
        return svc().accounts.login(body.login, body.password)

    @app.post("/api/auth/google", dependencies=[Depends(auth)])
    def login_google(body: GoogleLoginRequest, request: Request) -> SignedIn:
        auth_limiter.check(client_key(request))
        return svc().accounts.login_with_google(body.credential)

    @app.post("/api/auth/logout", status_code=204, dependencies=[Depends(auth)])
    def logout(request: Request) -> Response:
        svc().accounts.logout(request.headers.get(SESSION_HEADER, ""))
        return Response(status_code=204)

    @app.get("/api/auth/me")
    def me(user: User = Depends(current_user)) -> User:
        return user

    @app.get("/api/auth/options", dependencies=[Depends(auth)])
    def auth_options() -> dict:
        return {"signup_open": settings.allow_signup, "signup_code_required": settings.signup_code is not None,
                "google_client_id": settings.google_client_id}

    # ------------------------------------------------------------------ chats

    @app.get("/api/conversations")
    def list_conversations(user: User = Depends(current_user)) -> list[Conversation]:
        return svc().accounts.conversations(user)

    @app.get("/api/conversations/{conv_id}")
    def get_conversation(conv_id: CONV_ID, user: User = Depends(current_user)) -> ConversationDetail:
        return svc().accounts.conversation(user, conv_id)

    @app.delete("/api/conversations/{conv_id}", status_code=204)
    def delete_conversation(conv_id: CONV_ID, user: User = Depends(current_user)) -> Response:
        svc().accounts.delete_conversation(user, conv_id)
        return Response(status_code=204)

    # ------------------------------------------------------------------ system

    @app.get("/api/system")
    def system(user: User = Depends(current_user)) -> dict:
        s = svc()
        docs = s.documents.list(owner_id=user.user_id)
        by_status: dict[str, int] = {}
        for d in docs:
            by_status[d.status] = by_status.get(d.status, 0) + 1
        return {
            "version": __version__,
            "config": s.settings.public_summary(),
            "embedder": {**s.embedder.info.model_dump(), "fingerprint": s.embedder.info.fingerprint},
            "llm": {"provider": s.llm.name, "model": s.llm.model},
            "counts": {
                "documents": len(docs),
                "documents_by_status": by_status,
                "pages": sum(d.page_count or 0 for d in docs if d.status == "ready"),
                "chunks": sum(d.n_chunks for d in docs if d.status == "ready"),
                "collections": len({d.collection for d in docs}),
            },
            "consistency": consistency_summary(state["consistency"]),
        }

    @app.post("/api/maintenance/reconcile")
    def reconcile(user: User = Depends(current_user)) -> dict:
        with state["processing_lock"]:
            state["consistency"] = svc().documents.reconcile()
        return consistency_summary(state["consistency"])

    # ------------------------------------------------------------------ documents

    @app.get("/api/collections")
    def collections(user: User = Depends(current_user)) -> dict[str, int]:
        return svc().documents.collections(user.user_id)

    @app.get("/api/documents")
    def list_documents(user: User = Depends(current_user), collection: str | None = None) -> list[DocumentRecord]:
        return svc().documents.list(collection, owner_id=user.user_id)

    def _process_in_background(doc_ids: list[str]) -> None:
        with state["processing_lock"]:  # one ingestion at a time keeps memory and API usage bounded
            for doc_id in doc_ids:
                svc().documents.process(doc_id)

    @app.post("/api/documents", status_code=202)
    async def upload_documents(
        background: BackgroundTasks,
        files: Annotated[list[UploadFile], File(description="One or more PDF files")],
        user: User = Depends(current_user),
        collection: Annotated[str, Form()] = "default",
    ) -> UploadResponse:
        upload_limiter.check(f"user:{user.user_id}")
        s = svc()
        if len(files) > s.settings.max_files_per_request:
            raise HTTPException(422, {"code": "too_many_files",
                                      "message": f"At most {s.settings.max_files_per_request} files per upload."})
        results: list[UploadItemResult] = []
        accepted: list[str] = []
        for upload in files:
            # Read at most limit+1 bytes so an oversized file is rejected without buffering all of it.
            data = await upload.read(s.settings.max_upload_bytes + 1)
            name = upload.filename or "document.pdf"
            try:
                record = s.documents.submit(name, data, collection, owner_id=user.user_id)
            except EvidenceRAGError as exc:
                results.append(UploadItemResult(filename=name[:120], accepted=False, error_code=exc.code,
                                                error_message=exc.message))
                continue
            finally:
                await upload.close()
            accepted.append(record.doc_id)
            results.append(UploadItemResult(filename=record.filename, accepted=True, doc_id=record.doc_id,
                                            status=record.status))
        if accepted:
            background.add_task(_process_in_background, accepted)
        return UploadResponse(collection=collection, results=results)

    @app.get("/api/documents/{doc_id}")
    def get_document(doc_id: DOC_ID, user: User = Depends(current_user)) -> DocumentRecord:
        return owned(doc_id, user)

    @app.delete("/api/documents/{doc_id}", status_code=204)
    def delete_document(doc_id: DOC_ID, user: User = Depends(current_user)) -> Response:
        owned(doc_id, user)
        with state["processing_lock"]:
            svc().documents.delete(doc_id)
        return Response(status_code=204)

    @app.post("/api/documents/{doc_id}/reprocess", status_code=202)
    def reprocess(doc_id: DOC_ID, background: BackgroundTasks, user: User = Depends(current_user)) -> DocumentRecord:
        doc = owned(doc_id, user)
        if doc.status in ("processing", "deleting", "pending"):
            raise HTTPException(409, {"code": "document_busy", "message": f"Document is {doc.status}."})
        background.add_task(_process_in_background, [doc_id])
        return doc

    @app.get("/api/documents/{doc_id}/file")
    def document_file(doc_id: DOC_ID, user: User = Depends(current_user)) -> Response:
        doc = owned(doc_id, user)
        safe_name = re.sub(r"[^A-Za-z0-9._ -]", "_", doc.filename)[:120] or "document.pdf"
        return Response(content=svc().documents.original_pdf(doc_id), media_type="application/pdf", headers={
            "Content-Disposition": f'inline; filename="{safe_name}"',
            "Cache-Control": "private, max-age=300",
            "X-Content-Type-Options": "nosniff",
        })

    @app.get("/api/documents/{doc_id}/pages/{page_number}")
    def get_page(doc_id: DOC_ID, page_number: int, user: User = Depends(current_user)) -> PageResponse:
        owned(doc_id, user)
        for page in svc().documents.pages(doc_id):
            if page.page_number == page_number:
                return PageResponse(**page.model_dump(exclude={"char_start", "char_end"}))
        raise NotFound("Page not found.")

    @app.get("/api/documents/{doc_id}/pages/{page_number}/image")
    def page_image(doc_id: DOC_ID, page_number: int, user: User = Depends(current_user), zoom: float = 1.5) -> Response:
        owned(doc_id, user)
        png = svc().documents.render_page(doc_id, page_number, zoom=zoom)
        return Response(content=png, media_type="image/png", headers={"Cache-Control": "private, max-age=300"})

    # ------------------------------------------------------------------ retrieval / QA

    @app.get("/api/models")
    def answer_models(user: User = Depends(current_user)) -> list[dict]:
        """Answer models in fallback order, and which are resting after hitting a limit."""
        return svc().qa.models_status()

    @app.post("/api/retrieve")
    def retrieve(body: QueryRequest, user: User = Depends(current_user)) -> RetrievalResult:
        ask_limiter.check(f"user:{user.user_id}")
        return svc().retriever.retrieve(body.question, collection=body.collection, doc_ids=body.doc_ids,
                                        top_k=body.top_k, mode=body.mode, owner_id=user.user_id)

    @app.post("/api/ask")
    def ask(body: QueryRequest, user: User = Depends(current_user)) -> AskResponse:
        """Answer a question from the user's documents and save it (with the answer) to a chat."""
        ask_limiter.check(f"user:{user.user_id}")
        s = svc()
        if body.conversation_id is not None:
            s.accounts.require_conversation(user, body.conversation_id)  # fail before spending an LLM call
        result = s.qa.answer(body.question, collection=body.collection, doc_ids=body.doc_ids,
                             top_k=body.top_k, mode=body.mode, owner_id=user.user_id, model=body.model)
        message = s.accounts.record_answer(user, body.conversation_id, result.question, result.model_dump(mode="json"))
        return AskResponse(**result.model_dump(), conversation_id=message.conv_id, message_id=message.message_id)

    # ------------------------------------------------------------------ evaluation results (read-only)

    @app.get("/api/evaluation/runs", dependencies=[Depends(current_user)])
    def evaluation_runs() -> list[dict]:
        runs = []
        if RESULTS_DIR.is_dir():
            for path in sorted(RESULTS_DIR.iterdir(), reverse=True):
                summary = path / "summary.json"
                if path.is_dir() and summary.is_file():
                    runs.append(json.loads(summary.read_text()))
        return runs

    @app.get("/api/evaluation/runs/{run_id}", dependencies=[Depends(current_user)])
    def evaluation_run(run_id: str) -> dict:
        if not RUN_ID_RE.match(run_id):
            raise NotFound("Run not found.")
        base = RESULTS_DIR.resolve()
        path = (base / run_id).resolve()
        if base not in path.parents or not (path / "summary.json").is_file():
            raise NotFound("Run not found.")
        per_question = path / "per_question.jsonl"
        return {
            "summary": json.loads((path / "summary.json").read_text()),
            "per_question": [json.loads(line) for line in per_question.read_text().splitlines() if line.strip()]
            if per_question.is_file() else [],
        }

    return app


# ``uvicorn evidencerag.api.main:app``. Building the app is cheap; services connect in the lifespan hook.
app = create_app()
