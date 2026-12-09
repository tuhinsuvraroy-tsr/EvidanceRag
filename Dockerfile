# EvidenceRAG — single container running the FastAPI backend (internal, 127.0.0.1:8000)
# and the Streamlit UI (public, on $PORT; 7860 by default). Deployed on Render (render.yaml); Render sets $PORT.
#
#   docker build -t evidencerag .
#   docker run --env-file .env -p 7860:7860 evidencerag
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Run as an unprivileged user.
RUN useradd --create-home --uid 1000 app
WORKDIR /home/app/evidencerag

# Dependencies first (layer cache): exact versions from the lock file.
COPY --chown=app:app requirements-lock.txt ./
RUN pip install -r requirements-lock.txt

COPY --chown=app:app pyproject.toml README.md ./
COPY --chown=app:app src ./src
RUN pip install --no-deps .

COPY --chown=app:app frontend ./frontend
COPY --chown=app:app .streamlit ./.streamlit
COPY --chown=app:app evaluation/results ./evaluation/results
COPY --chown=app:app deploy/start.sh ./start.sh
RUN chmod +x start.sh

USER app
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"7860\")}/_stcore/health', timeout=4)"
CMD ["./start.sh"]
