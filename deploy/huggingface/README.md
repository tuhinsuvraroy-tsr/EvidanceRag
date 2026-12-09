---
title: EvidenceRAG
emoji: 📑
colorFrom: gray
colorTo: green
sdk: docker
app_port: 7860
pinned: false
short_description: Evidence-grounded answers from PDFs with page citations
---

# Deploying EvidenceRAG to Hugging Face Spaces

> This file is the **Space README** (the YAML block above configures the Space). The project's own
> README lives at the repository root. Nothing here has been deployed by the build process — these are
> the steps for you to run.

## 1. Create the Space

1. <https://huggingface.co/new-space> → SDK **Docker** → template **Blank** → choose public or private.
2. A private Space is the safest choice while you test (only you can open it).

## 2. Add secrets (Space → Settings → Variables and secrets → *New secret*)

| Secret | Required | Value |
|---|---|---|
| `EVIDENCERAG_LLM_API_KEY` | yes | Gemini API key |
| `EVIDENCERAG_PINECONE_API_KEY` | yes | Pinecone API key |
| `EVIDENCERAG_DATABASE_URL` | yes | Supabase **session pooler** URI (IPv4) — the direct `db.<ref>.supabase.co` host is IPv6-only and will not resolve from Spaces |
| `EVIDENCERAG_APP_PASSWORD` | strongly recommended for public Spaces | any strong password — without it anyone can upload documents and spend your Gemini quota |

Also add the **variable** (not secret) `EVIDENCERAG_SOURCE_URL` = your public GitHub repository URL. The project is
AGPL-3.0: users of the deployed app must be able to get its source, and the UI links to this URL.

Use **new** keys for deployment — never reuse keys that have been pasted anywhere else.

## 3. Push the code

```bash
git remote add space https://huggingface.co/spaces/<your-username>/evidencerag
```

The Space needs this YAML front matter in *its* `README.md`. The simplest approach is a separate
branch for the Space whose README is this file:

```bash
git checkout -b space
cp deploy/huggingface/README.md README.md
git add README.md && git commit -m "Space README"
git push space space:main
```

The Space builds the root `Dockerfile` and serves the UI on port 7860. The API runs inside the same
container on 127.0.0.1:8000 and is not exposed.

## 4. Verify

* Space logs show `Start-up consistency check: ...` and Streamlit's URL line.
* Open the Space → **System & privacy** shows document/vector counts and the data-flow list.
* Upload a small PDF, ask a question, open a cited page.

## Operational notes

* **Supabase Free projects pause after 7 days of inactivity.** The app then shows "database unreachable" (HTTP 503).
  Resume the project from the Supabase dashboard; no data is lost. Using the demo at least weekly avoids this.
* Free Spaces sleep when idle; the first request after sleeping takes ~30–60 s.
* All state lives in Supabase + Pinecone, so restarts and rebuilds lose nothing.
* The Gemini free tier is rate-limited; the UI shows "rate limited — try again" rather than hanging.
