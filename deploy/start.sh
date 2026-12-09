#!/bin/sh
# Starts the API (private, loopback only) and the UI (public). If either process exits, the
# container exits so the platform restarts it.
set -eu

# The UI and API share a per-container secret so the API is never callable without it, even from
# inside the container. Provide EVIDENCERAG_API_TOKEN yourself to keep it stable across restarts.
if [ -z "${EVIDENCERAG_API_TOKEN:-}" ]; then
    EVIDENCERAG_API_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
    export EVIDENCERAG_API_TOKEN
fi
export EVIDENCERAG_API_URL="http://127.0.0.1:8000"

uvicorn evidencerag.api.main:app --host 127.0.0.1 --port 8000 --proxy-headers &
API_PID=$!

streamlit run frontend/app.py --server.address 0.0.0.0 --server.port "${PORT:-7860}" --server.headless true &
UI_PID=$!

# Exit as soon as either process stops.
while kill -0 "$API_PID" 2>/dev/null && kill -0 "$UI_PID" 2>/dev/null; do
    sleep 5
done
echo "A process exited; stopping container." >&2
kill "$API_PID" "$UI_PID" 2>/dev/null || true
exit 1
