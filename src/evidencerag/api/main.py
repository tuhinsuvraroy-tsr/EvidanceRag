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
from evidencerag.api.schemas import PageResponse, QueryRequest, UploadItemResult, UploadResponse
from evidencerag.api.security import RateLimiter, check_token, client_key
from evidencerag.config import Settings, get_settings
from evidencerag.errors import EvidenceRAGError, NotFound
from evidencerag.logging_setup import configure_logging, request_id_var
from evidencerag.models import DocumentRecord, RetrievalResult
from evidencerag.services.container import AppServices, build_services
from evidencerag.services.documents import ConsistencyReport
from evidencerag.services.qa import AnswerResult

log = logging.getLogger(__name__)
DOC_ID = Annotated[str, PathParam(pattern=r"^[0-9a-f]{16}$")]
RUN_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,120}$")
RESULTS_DIR = Path("evaluation/results")


def create_app(services: AppServices | None = None, settings: Settings | None = None) -> FastAPI:
    settings = settings or (services.settings if services else get_settings())
    configure_logging(settings.log_level)
    state: dict = {"services": services, "consistency": None, "processing_lock": threading.Lock()}
    ask_limiter = RateLimiter(limit=20, window_s=60)
    upload_limiter = RateLimiter(limit=10, window_s=300)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if state["services"] is None:
            state["services"] = build_services(settings)
        try:
            state["consistency"] = state["services"].documents.reconcile(startup=True)
            log.info("Start-up consistency check: %s", state["consistency"].model_dump(exclude={"checked_at"}))
        except Exception:
            log.exception("Start-up consistency check failed")
        yield
        state["services"].close()

    app = FastAPI(
        title="EvidenceRAG API",
        version=__version__,
        description="Evidence-grounded question answering over uploaded PDFs.",
        lifespan=lifespan,
    )

    def svc() -> AppServices:
        return state["services"]

    token = settings.api_token.get_secret_value() if settings.api_token else None

    def auth(request: Request) -> None:
        check_token(request, token)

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
        return {"status": "ok", "version": __version__}

    @app.get("/api/system", dependencies=[Depends(auth)])
    def system() -> dict:
        s = svc()
        docs = s.documents.list()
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
                "vectors_by_collection": s.vectors.namespace_counts(),
            },
            "consistency": state["consistency"].model_dump() if state["consistency"] else None,
        }

    @app.post("/api/maintenance/reconcile", dependencies=[Depends(auth)])
    def reconcile() -> ConsistencyReport:
        with state["processing_lock"]:
            state["consistency"] = svc().documents.reconcile()
        return state["consistency"]

    # ------------------------------------------------------------------ documents

    @app.get("/api/collections", dependencies=[Depends(auth)])
    def collections() -> dict[str, int]:
        return svc().documents.collections()

    @app.get("/api/documents", dependencies=[Depends(auth)])
    def list_documents(collection: str | None = None) -> list[DocumentRecord]:
        return svc().documents.list(collection)

    def _process_in_background(doc_ids: list[str]) -> None:
        with state["processing_lock"]:  # one ingestion at a time keeps memory and API usage bounded
            for doc_id in doc_ids:
                svc().documents.process(doc_id)

    @app.post("/api/documents", status_code=202, dependencies=[Depends(auth)])
    async def upload_documents(
        request: Request,
        background: BackgroundTasks,
        files: Annotated[list[UploadFile], File(description="One or more PDF files")],
        collection: Annotated[str, Form()] = "default",
    ) -> UploadResponse:
        upload_limiter.check(client_key(request))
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
                record = s.documents.submit(name, data, collection)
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

    @app.get("/api/documents/{doc_id}", dependencies=[Depends(auth)])
    def get_document(doc_id: DOC_ID) -> DocumentRecord:
        return svc().documents.get(doc_id)

    @app.delete("/api/documents/{doc_id}", status_code=204, dependencies=[Depends(auth)])
    def delete_document(doc_id: DOC_ID) -> Response:
        with state["processing_lock"]:
            svc().documents.delete(doc_id)
        return Response(status_code=204)

    @app.post("/api/documents/{doc_id}/reprocess", status_code=202, dependencies=[Depends(auth)])
    def reprocess(doc_id: DOC_ID, background: BackgroundTasks) -> DocumentRecord:
        doc = svc().documents.get(doc_id)
        if doc.status in ("processing", "deleting", "pending"):
            raise HTTPException(409, {"code": "document_busy", "message": f"Document is {doc.status}."})
        background.add_task(_process_in_background, [doc_id])
        return doc

    @app.get("/api/documents/{doc_id}/pages/{page_number}", dependencies=[Depends(auth)])
    def get_page(doc_id: DOC_ID, page_number: int) -> PageResponse:
        for page in svc().documents.pages(doc_id):
            if page.page_number == page_number:
                return PageResponse(**page.model_dump(exclude={"char_start", "char_end"}))
        raise NotFound("Page not found.")

    @app.get("/api/documents/{doc_id}/pages/{page_number}/image", dependencies=[Depends(auth)])
    def page_image(doc_id: DOC_ID, page_number: int, zoom: float = 1.5) -> Response:
        png = svc().documents.render_page(doc_id, page_number, zoom=zoom)
        return Response(content=png, media_type="image/png", headers={"Cache-Control": "private, max-age=300"})

    # ------------------------------------------------------------------ retrieval / QA

    @app.post("/api/retrieve", dependencies=[Depends(auth)])
    def retrieve(body: QueryRequest, request: Request) -> RetrievalResult:
        ask_limiter.check(client_key(request))
        return svc().retriever.retrieve(body.question, collection=body.collection, doc_ids=body.doc_ids,
                                        top_k=body.top_k, mode=body.mode)

    @app.post("/api/ask", dependencies=[Depends(auth)])
    def ask(body: QueryRequest, request: Request) -> AnswerResult:
        ask_limiter.check(client_key(request))
        return svc().qa.answer(body.question, collection=body.collection, doc_ids=body.doc_ids,
                               top_k=body.top_k, mode=body.mode)

    # ------------------------------------------------------------------ evaluation results (read-only)

    @app.get("/api/evaluation/runs", dependencies=[Depends(auth)])
    def evaluation_runs() -> list[dict]:
        runs = []
        if RESULTS_DIR.is_dir():
            for path in sorted(RESULTS_DIR.iterdir(), reverse=True):
                summary = path / "summary.json"
                if path.is_dir() and summary.is_file():
                    runs.append(json.loads(summary.read_text()))
        return runs

    @app.get("/api/evaluation/runs/{run_id}", dependencies=[Depends(auth)])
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
