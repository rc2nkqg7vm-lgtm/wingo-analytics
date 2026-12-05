#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [ -x ".venv/bin/python" ]; then
    exec .venv/bin/python -m streamlit run app.py --server.port=8501
else
    exec python3 -m streamlit run app.py --server.port=8501
fi
