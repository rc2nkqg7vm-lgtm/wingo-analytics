"""Enterprise Security, Secret Masking, and Sanitization Engine for WinGo Analytics.

Ensures zero credential leakage across:
- API responses and REST payloads.
- Structured JSON and rotating text logs.
- Streamlit UI session state and parameter displays.
- Traceback strings and error messages.
"""

from __future__ import annotations

import re
import secrets
from typing import Any

SENSITIVE_KEY_PATTERNS = re.compile(
    r"(password|passwd|pwd|token|secret|api_key|apikey|auth|bearer|credentials|private_key|access_key)",
    re.IGNORECASE,
)

BEARER_PATTERN = re.compile(r"(?:Bearer|Basic)\s+([A-Za-z0-9_\-\./+=]{8,})", re.IGNORECASE)
API_KEY_PATTERN = re.compile(r"(wg_[A-Za-z0-9_\-]{16,})", re.IGNORECASE)
TELEGRAM_BOT_URL_PATTERN = re.compile(r"(https?://api\.telegram\.org/bot)([^/\s]+)", re.IGNORECASE)
TELEGRAM_TOKEN_PATTERN = re.compile(r"\b(\d{8,12}:[A-Za-z0-9_-]{30,})\b")
PASSWORD_ASSIGN_PATTERN = re.compile(
    r"""(["']?(?:password|passwd|pwd|secret|token|api_key|apikey|x-api-key|access_key|private_key|auth|credentials)["']?\s*[:=]\s*)(?:"([^"]*)"|'([^']*)'|([^\s,'"}]+))""",
    re.IGNORECASE,
)


def mask_secret_string(val: str, keep_start: int = 3, keep_end: int = 3) -> str:
    """Mask a secret string preserving only prefix and suffix hints if long enough."""
    if not val:
        return ""
    length = len(val)
    if length <= (keep_start + keep_end + 2):
        return "********"
    return f"{val[:keep_start]}...[REDACTED]...{val[-keep_end:]}"


def sanitize_log_message(msg: str) -> str:
    """Redact bearer tokens, API keys, Telegram bot tokens, and password patterns from log strings."""
    if msg is None:
        return ""
    text = msg if isinstance(msg, str) else str(msg)
    if not text:
        return ""

    def _replace_bearer(match: re.Match) -> str:
        tok = match.group(1)
        return f"Bearer {mask_secret_string(tok, 2, 2)}"

    def _replace_api_key(match: re.Match) -> str:
        tok = match.group(1)
        return mask_secret_string(tok, 3, 2)

    def _replace_tg_url(match: re.Match) -> str:
        return f"{match.group(1)}{mask_secret_string(match.group(2), 2, 2)}"

    def _replace_tg_tok(match: re.Match) -> str:
        return mask_secret_string(match.group(1), 2, 2)

    def _replace_assign(match: re.Match) -> str:
        prefix = match.group(1)
        if match.group(2) is not None:
            return f'{prefix}"********"'
        if match.group(3) is not None:
            return f"{prefix}'********'"
        return f"{prefix}********"

    cleaned = BEARER_PATTERN.sub(_replace_bearer, text)
    cleaned = API_KEY_PATTERN.sub(_replace_api_key, cleaned)
    cleaned = TELEGRAM_BOT_URL_PATTERN.sub(_replace_tg_url, cleaned)
    cleaned = TELEGRAM_TOKEN_PATTERN.sub(_replace_tg_tok, cleaned)
    cleaned = PASSWORD_ASSIGN_PATTERN.sub(_replace_assign, cleaned)
    return cleaned


def mask_sensitive_data(data: Any, max_depth: int = 5) -> Any:
    """Recursively traverse arbitrary data structures and redact fields with sensitive keys."""
    if max_depth < 0:
        return "..."

    if isinstance(data, dict):
        masked: dict[str, Any] = {}
        for k, v in data.items():
            str_key = str(k)
            if SENSITIVE_KEY_PATTERNS.search(str_key):
                if isinstance(v, str):
                    masked[str_key] = mask_secret_string(v)
                else:
                    masked[str_key] = "********"
            else:
                masked[str_key] = mask_sensitive_data(v, max_depth=max_depth - 1)
        return masked

    if isinstance(data, (list, tuple, set, frozenset)):
        masked_list = [mask_sensitive_data(item, max_depth=max_depth - 1) for item in data]
        if hasattr(data, "_fields"):
            return type(data)(*masked_list)
        return type(data)(masked_list)

    if isinstance(data, str):
        return sanitize_log_message(data)

    return data


def generate_enterprise_token(prefix: str = "wg_") -> str:
    """Generate high-entropy cryptographically secure API token."""
    return f"{prefix}{secrets.token_urlsafe(32)}"
