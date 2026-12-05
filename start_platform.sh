#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PY=".venv/bin/python"
if [[ ! -x "$PY" ]]; then
  PY="python3"
fi

echo "[WinGo Platform] Starting background poller & FastAPI API..."
"$PY" run_poller.py --mode yaarwin --type-id 30 --interval 30 &
POLLER_PID=$!
"$PY" -m uvicorn api.server:app --host 127.0.0.1 --port 8000 &
API_PID=$!

cleanup() {
  echo "[WinGo Platform] Stopping background processes..."
  kill "$POLLER_PID" "$API_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "[WinGo Platform] Starting Streamlit Control Center on http://127.0.0.1:8501 ..."
"$PY" -m streamlit run app.py --server.port 8501
