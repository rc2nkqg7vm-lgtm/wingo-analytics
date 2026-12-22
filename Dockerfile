# syntax=docker/dockerfile:1.4
# Multi-stage Enterprise Production Image for WinGo Analytics

# Stage 1: Build Dependencies
FROM python:3.12-slim AS builder

WORKDIR /build
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir --user -r requirements.txt

# Stage 2: Hardened Runtime
FROM python:3.12-slim AS runtime

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    WINGO_BIND_HOST=0.0.0.0 \
    PATH="/home/wingo/.local/bin:$PATH"

# Create unprivileged enterprise service account
RUN groupadd -g 10001 wingo && \
    useradd -u 10001 -g wingo -s /bin/bash -m wingo && \
    mkdir -p /app/data /app/logs /app/backups /app/certs && \
    chown -R wingo:wingo /app

# Copy installed wheels and dependencies from builder
COPY --from=builder --chown=wingo:wingo /root/.local /home/wingo/.local

# Copy application source code
COPY --chown=wingo:wingo . /app

USER wingo:wingo

# Expose Streamlit UI (8501) and FastAPI AI/GPU Server (8000)
EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/live', timeout=3)" || exit 1

ENTRYPOINT ["python", "-m", "operations.supervisor"]
CMD []
