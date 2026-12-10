"""Production Logging Configuration with Rotating File Handlers, JSONL & Sanitization.

Ensures:
- Rotating text logs (15 MB max per file, 5 historical archives) in ``logs/``.
- Structured JSONL logs (15 MB max per file, 5 historical archives) for SIEM/Datadog/ELK.
- Zero-leak secret sanitization redacting tokens, keys, and credentials from all records.
- Thread-safe, cross-platform log management with ISO 8601 & IST (+05:30) timestamps.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import sys
import traceback
from typing import Optional

from core.security import sanitize_log_message
from time_service.clock import format_ist_timestamp

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_LOG_DIR = _PROJECT_ROOT / "logs"

_DEFAULT_FORMAT = "%(asctime)s [%(levelname)s] [%(name)s:%(threadName)s] %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


class EnterpriseSanitizingFormatter(logging.Formatter):
    """Sanitizes sensitive tokens, keys, and passwords from formatted log lines."""

    def format(self, record: logging.LogRecord) -> str:
        formatted = super().format(record)
        return sanitize_log_message(formatted)


class EnterpriseJSONFormatter(logging.Formatter):
    """Outputs standardized, single-line JSON log objects for SIEM / Splunk / Datadog / ELK."""

    def format(self, record: logging.LogRecord) -> str:
        now_u = datetime.now(timezone.utc)
        clean_msg = sanitize_log_message(record.getMessage())
        payload = {
            "timestamp_utc": now_u.isoformat(),
            "timestamp_ist": format_ist_timestamp(now_u),
            "level": record.levelname,
            "logger": record.name,
            "thread": record.threadName,
            "process_pid": os.getpid(),
            "message": clean_msg,
            "module": record.module,
            "line": record.lineno,
        }
        if record.exc_info and record.exc_info[1]:
            payload["exception"] = sanitize_log_message("".join(traceback.format_exception(*record.exc_info)))
        return json.dumps(payload, ensure_ascii=False)


def setup_production_logging(
    log_name: str = "wingo_production",
    *,
    level: int = logging.INFO,
    max_bytes: int = 15 * 1024 * 1024,  # 15 MB
    backup_count: int = 5,
    log_dir: Optional[str | Path] = None,
    attach_console: bool = True,
    enable_jsonl: bool = True,
) -> logging.Logger:
    """Initialize and return an enterprise-grade rotating logger with both text and JSONL sinks."""
    target_dir = (Path(log_dir) if log_dir is not None else _LOG_DIR).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    log_file_text = (target_dir / f"{log_name}.log").resolve()
    log_file_json = (target_dir / f"{log_name}.jsonl").resolve()

    root_logger = logging.getLogger()
    if root_logger.level > level or root_logger.level == logging.NOTSET:
        root_logger.setLevel(level)

    text_formatter = EnterpriseSanitizingFormatter(_DEFAULT_FORMAT, datefmt=_DATE_FORMAT)
    json_formatter = EnterpriseJSONFormatter()

    # 1. Text Rotating File Handler
    has_text_handler = any(
        isinstance(h, RotatingFileHandler) and getattr(h, "baseFilename", "") == str(log_file_text)
        for h in root_logger.handlers
    )
    if not has_text_handler:
        fh_text = RotatingFileHandler(
            str(log_file_text),
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
            delay=True,
        )
        fh_text.setLevel(level)
        fh_text.setFormatter(text_formatter)
        root_logger.addHandler(fh_text)

    # 2. JSONL Rotating File Handler for Enterprise Ingestion
    if enable_jsonl:
        has_json_handler = any(
            isinstance(h, RotatingFileHandler) and getattr(h, "baseFilename", "") == str(log_file_json)
            for h in root_logger.handlers
        )
        if not has_json_handler:
            fh_json = RotatingFileHandler(
                str(log_file_json),
                maxBytes=max_bytes,
                backupCount=backup_count,
                encoding="utf-8",
                delay=True,
            )
            fh_json.setLevel(level)
            fh_json.setFormatter(json_formatter)
            root_logger.addHandler(fh_json)

    # 3. Sanitized Console Stream Handler
    if attach_console:
        has_console = any(
            type(h) is logging.StreamHandler and getattr(h, "stream", None) is sys.stdout
            for h in root_logger.handlers
        )
        if not has_console:
            if hasattr(sys.stdout, "reconfigure"):
                try:
                    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
                except Exception:
                    pass
            if hasattr(sys.stderr, "reconfigure"):
                try:
                    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
                except Exception:
                    pass
            ch = logging.StreamHandler(sys.stdout)
            ch.setLevel(level)
            ch.setFormatter(text_formatter)
            root_logger.addHandler(ch)

    return logging.getLogger(log_name)


def get_production_logger(name: str) -> logging.Logger:
    """Retrieve a named child logger under production configuration."""
    return logging.getLogger(name)
