# EvidenceRAG

**Evidence-grounded question answering over research papers — every sentence cites the passage it came from,
and the system says "insufficient evidence" instead of guessing.**

EvidenceRAG is two things, kept architecturally separate:

1. **A document-intelligence app** — upload PDFs, ask questions across one or many papers, get answers whose
   citations are *validated* against the evidence actually retrieved, and open the original page behind any citation.
2. **A RAG evaluation framework** — reproducible experiments over chunking, embeddings, retrieval method and
   generation, with retrieval metrics (Recall/Precision/MRR/nDCG@k), abstention and citation metrics, bootstrap
   confidence intervals and paired comparisons.

> **Status (honest):** the application and evaluation framework are implemented and tested (136 automated tests,
> 87 % line coverage offline, plus a live end-to-end test against the real services). The only experiment results
> so far are on a **synthetic** pipeline-test corpus; the human-verified benchmark is **not written yet**
> (`evaluation/benchmarks/v1`, status *incomplete*). No research claims are made.

---

## Why it is not "just another PDF chatbot"

| Typical PDF chatbot | EvidenceRAG |
|---|---|
| LLM writes "(page 4)" — may be invented | Model may only cite opaque labels (`E1..Ek`) of passages it was given; the app maps labels to document + page. Unknown labels are flagged as **fabricated**; an answer with no valid citation is **withheld**. |
| Always answers | Distinguishes *answered / partial / insufficient evidence / ambiguous*; optional calibrated similarity gate before the LLM. |
| Numbers can drift | Every number in a sentence must appear in its cited passage, or the sentence is marked *weakly supported*. |
| "It looks good" | Retrieval and generation are measured on a benchmark with 95 % bootstrap CIs; runs are compared with paired bootstrap tests. |
| Vector DB is the database | Postgres is the source of truth (incl. embeddings); Pinecone is a derived index that is checked and repaired at start-up. |

## Screenshots

| Ask: cross-document answer with validated citations | Original page behind a citation |
|---|---|
| ![Ask](docs/screenshots/ask-comparison.jpg) | ![Source page](docs/screenshots/source-page.jpg) |
| **Evaluation runs with 95 % CIs** (synthetic self-test) | **System & privacy: data flows, consistency** |
| ![Evaluation](docs/screenshots/evaluation.jpg) | ![System](docs/screenshots/system-privacy.jpg) |

The 68 s latency visible in the first screenshot was caused by Gemini rate-limit waits; it led to the retry budget and
a fallback model. Typical answers now take 3–7 s.

## Architecture

```mermaid
flowchart LR
  subgraph UI["Streamlit UI (public :7860)"]
    Ask & Docs[Documents] & Eval[Evaluation] & Sys[System]
  end
  UI -->|HTTP + bearer token| API["FastAPI (127.0.0.1:8000)"]
  API --> DS[DocumentService] & QA[QAService]
  DS --> EX[PyMuPDF extraction<br/>layout + headers + sections] --> CH[Chunker<br/>sentence / fixed tokens]
  CH --> EMB[Gemini embeddings<br/>768-d, task-typed]
  EMB --> PG[(Neon Postgres<br/>documents · pages · chunks · embeddings · PDFs)]
  EMB --> PC[(Pinecone<br/>vectors + location metadata)]
  QA --> RET[Retriever<br/>dense · BM25 · hybrid RRF] --> PC & PG
  QA --> GEN[Gemini generation<br/>structured JSON] --> VAL[Citation validator]
  EV["evidencerag_eval (separate package)"] -.uses.-> DS & RET & QA
```

**Consistency.** Postgres is the source of truth and also stores every chunk's embedding; Pinecone is a derived
index holding vectors and page locations only (no text). Retrieval only returns chunks of documents marked *ready*,
and a reconciliation pass at start-up repairs every interruption point (interrupted ingestion, interrupted deletion,
orphaned or missing vectors) — re-indexing from stored embeddings, without paying to re-embed.

**Security.** Uploads are validated before parsing (type, magic bytes, size, page count) and stored by content hash;
retrieved text is treated as untrusted (prompt-injection markers neutralised, rules kept in the system instruction);
SQL is fully parameterised; the API listens on loopback behind a bearer token, with rate limits and an optional UI
password; logs never contain document text or questions; secrets live only in environment variables.

## Tech stack

| Concern | Choice | Why (short) |
|---|---|---|
| PDF extraction | PyMuPDF 2.2 | Fast, accurate text blocks with coordinates → column-aware reading order, header/footer removal, page labels |
| Chunking | Own implementation | Exact-substring chunks with page ranges; sentence-packing or fixed token windows; configurable size/overlap |
| Embeddings | Gemini `gemini-embedding-001`, 768-d | Asymmetric `RETRIEVAL_DOCUMENT`/`RETRIEVAL_QUERY` task types; Matryoshka truncation (re-normalised) |
| Vector search | Pinecone serverless (cosine) | Managed, deployable; namespaces = collections; metadata filters for per-document scope |
| Metadata | Neon serverless Postgres (psycopg 3) | Transactions, cascade deletes, stores embeddings so the index is rebuildable without re-embedding; scales to zero and wakes on the next query |
| Lexical retrieval | Own BM25 + reciprocal rank fusion | Exact identifiers (dataset names, "BLEU-4", numbers) |
| Generation | Gemini `gemini-3.5-flash` (fallback `flash-lite`), JSON schema output | Structured answers with per-sentence citations; the model version that answered is recorded |
| API / UI | FastAPI + Streamlit | Thin HTTP layer over services; UI talks only to the API |
| Evaluation | Own metrics (NumPy) + bootstrap | Span-based relevance, graded nDCG, paired comparisons |
| Tests | pytest, httpx MockTransport | Offline fakes for every external service + a live end-to-end test |

No LangChain/LlamaIndex: every RAG step is implemented and testable in this repository.

## Quick start (local)

Requirements: Python **3.14**, a Gemini API key, a Pinecone API key, a Postgres database (Neon's free plan works).

```bash
python3.14 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt && pip install -e ".[dev]"
cp .env.example .env            # then fill in the three required credentials
evidencerag init                # creates the Postgres schema and Pinecone index (idempotent)
```

Run the backend and the UI in two terminals:

```bash
uvicorn evidencerag.api.main:app --host 127.0.0.1 --port 8000
```

```bash
streamlit run frontend/app.py
```

Open <http://localhost:8501>. API docs: <http://127.0.0.1:8000/docs>.

**Offline mode (no keys):** set `EVIDENCERAG_METADATA_BACKEND=memory`, `EVIDENCERAG_VECTOR_BACKEND=memory`,
`EVIDENCERAG_EMBEDDING_BACKEND=hashing`, `EVIDENCERAG_LLM_PROVIDER=mock` — useful for UI work; answers are
extractive and lexical only.

## Using it

1. **Documents** → upload one or more text-based PDFs into a collection. Status moves *Queued → Processing →
   Ready* (or *Failed* with a reason: encrypted, scanned/no text layer, corrupt, too many pages…).
2. **Ask** → choose a collection, optionally limit to specific documents, ask. The answer shows a status badge,
   sentences with citation chips, and the ranked evidence (rank, score type, page, section). *View source page*
   renders the original PDF page.
3. **Evaluation** → browse experiment runs with confidence intervals and per-question results.
4. **System & privacy** → models, configuration, where data is sent, and the storage consistency report.

CLI equivalents: `evidencerag ingest paper.pdf`, `evidencerag ask "question"`, `evidencerag reconcile`,
`evidencerag rebuild-index`, `evidencerag status`.

## Tests

```bash
pytest                                   # 136 offline tests (unit, integration, API, security, eval runner)
pytest --cov=evidencerag --cov=evidencerag_eval
set -a; . ./.env; set +a; pytest -m slow tests/e2e -s   # live: Neon + Pinecone + Gemini, cleans up after itself
```

## Evaluation

```bash
python scripts/make_synthetic_corpus.py                       # synthetic pipeline-test corpus
evidencerag-eval run evaluation/configs/selftest_hashing.yaml # offline, free
evidencerag-eval run evaluation/configs/synthetic_gemini_dense.yaml   # real embeddings + LLM (small cost)
evidencerag-eval compare <run_a> <run_b> --metric mrr         # paired bootstrap difference
evidencerag-eval rating-sheet <run_id>                        # CSV for human judgement of answers
```

Gold evidence is stored as **verbatim text spans**, not chunk IDs, so chunk-size experiments are comparable.
Retrieval is scored with Hit/Recall/Precision/nDCG@k and MRR (graded relevance); answers with abstention precision/recall,
citation precision/recall and a lexical answer-overlap proxy; correctness and faithfulness are rated by a human via
`rating-sheet`. Every metric is reported with a 95 % bootstrap confidence interval.

**Current results — synthetic pipeline self-test only (3 fictional papers, 14 questions):**

| Retrieval | Recall@5 | MRR | nDCG@5 |
|---|---|---|---|
| dense (gemini-embedding-001, 768-d) | 1.000 [1.00, 1.00] | 0.864 [0.73, 1.00] | 0.876 [0.78, 0.96] |
| BM25 | 1.000 [1.00, 1.00] | 0.909 [0.77, 1.00] | 0.933 [0.83, 1.00] |
| hybrid (RRF) | 1.000 [1.00, 1.00] | 0.909 [0.77, 1.00] | 0.931 [0.85, 1.00] |

Paired dense→BM25 difference in MRR: +0.045, 95 % CI [−0.14, +0.23] — no reliable difference. Generation
(gemini-3.5-flash-lite): 11/11 answerable questions answered, 3/3 unanswerable correctly declined, citation precision
and recall 1.00, no fabricated citations. These numbers only show that the pipeline works end to end; the synthetic
questions reuse document wording, so ceiling scores are expected. Real results await the human-verified benchmark.

## Deployment

A single Docker image runs the API (loopback only, protected by a per-container token) and the UI (on `$PORT`).
All state lives in Postgres + Pinecone, so the container is stateless. It is deployed on Northflank as a
*combined service* (build from this repository's Dockerfile and deploy in one step):

1. Northflank → project → **Create new → Secret group**: add `EVIDENCERAG_LLM_API_KEY`, `EVIDENCERAG_PINECONE_API_KEY`,
   `EVIDENCERAG_DATABASE_URL` (Neon *pooled* connection string), `EVIDENCERAG_APP_PASSWORD` and
   `EVIDENCERAG_SOURCE_URL` (this repository's URL), restricted to runtime variables.
2. **Create new → Combined service** → this GitHub repository and branch → build type **Dockerfile** (`/Dockerfile`,
   context `/`) → port **7860**, HTTP, **public** → smallest plan with 512 MB RAM.
3. Deploy. Northflank builds the image on every push and serves it at a `*.code.run` URL.

Run the same image locally: `docker build -t evidencerag . && docker run --env-file .env -p 7860:7860 evidencerag`.

## Limitations

* Text-based PDFs only; scanned PDFs are rejected with a clear message (no OCR yet). Tables/equations are linearised.
* Citation checking is lexical (word overlap + numbers), not semantic entailment.
* The similarity-threshold abstention gate is off until calibrated on a dev split.
* Document text is sent to Google (embeddings, generation) and vectors to Pinecone — do not upload confidential documents to a public demo.
* Single-process rate limiting and background ingestion (fine for a demo, not for multi-worker production).

## Repository map

```
src/evidencerag/        product: ingestion, chunking, embeddings, storage, retrieval, generation, citations, services, api
src/evidencerag_eval/   evaluation framework (benchmark schema, metrics, runner, CLI) — imports the product, never the reverse
frontend/               Streamlit UI (talks to the API only)
evaluation/             benchmarks, experiment configs, results
tests/                  unit · integration · security · e2e (live)
deploy/                 container start script
```

## Licence

Copyright (C) 2026 *your name here*. EvidenceRAG is free software under the **GNU Affero General Public License
v3.0 or later** ([LICENSE](LICENSE)).
It is AGPL because its PDF engine, PyMuPDF, is AGPL-licensed and Artifex requires server-deployed applications
using it to publish their full source under the AGPL. All other
dependencies are permissive or LGPL and compatible ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
A public deployment must offer its source to users: set `EVIDENCERAG_SOURCE_URL` and the UI links to it.
