"""RBAC Authentication, Password/Token Hashing, and Security Audit Logger."""

from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path
import secrets
from typing import Any, Optional
import uuid

from database.connection import get_db_path, scoped_connection
from database.schema import initialize_schema

ROLE_RANK: dict[str, int] = {"Viewer": 1, "Operator": 2, "Admin": 3}


def hash_password(password: str, salt: Optional[str] = None) -> str:
    salt_hex = salt or secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_hex.encode("utf-8"), 120_000)
    return f"pbkdf2_sha256${salt_hex}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        algo, salt_hex, expected_hex = stored_hash.split("$", 2)
        if algo != "pbkdf2_sha256":
            return False
        candidate = hash_password(password, salt=salt_hex).split("$", 2)[2]
        return hmac.compare_digest(candidate, expected_hex)
    except Exception:
        return False


def hash_api_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class RBACManager:
    """Manages Admin / Operator / Viewer identities, API tokens, and immutable audit events."""

    def __init__(self, db_path: Optional[str | Path] = None) -> None:
        self.db_path = Path(db_path).resolve() if db_path is not None else get_db_path()

    def create_or_update_user(
        self,
        username: str,
        role: str,
        *,
        password: Optional[str] = None,
        api_token: Optional[str] = None,
    ) -> dict[str, Any]:
        clean_user = username.strip()
        if not clean_user or role not in ROLE_RANK:
            raise ValueError(f"Invalid username or role '{role}' (allowed: {list(ROLE_RANK)})")
        pw_hash = hash_password(password or secrets.token_urlsafe(18))
        raw_token = api_token or f"wg_{secrets.token_urlsafe(24)}"
        tok_hash = hash_api_token(raw_token)

        with scoped_connection(self.db_path, read_only=False, timeout=8.0) as conn:
            initialize_schema(conn)
            conn.execute(
                """
                INSERT OR REPLACE INTO users_rbac (username, role, password_hash, api_token_hash, enabled, updated_at)
                VALUES (?, ?, ?, ?, TRUE, current_timestamp)
                """,
                [clean_user, role, pw_hash, tok_hash],
            )
        return {"username": clean_user, "role": role, "api_token": raw_token}

    def authenticate_token(self, token: str) -> Optional[dict[str, str]]:
        if not token or not self.db_path.exists():
            return None
        thash = hash_api_token(token.strip())
        with scoped_connection(self.db_path, read_only=True, timeout=5.0) as conn:
            row = conn.execute(
                "SELECT username, role FROM users_rbac WHERE api_token_hash = ? AND enabled = TRUE",
                [thash],
            ).fetchone()
        if not row:
            return None
        return {"username": str(row[0]), "role": str(row[1])}

    def authenticate_password(self, username: str, password: str) -> Optional[dict[str, str]]:
        if not self.db_path.exists():
            return None
        with scoped_connection(self.db_path, read_only=True, timeout=5.0) as conn:
            row = conn.execute(
                "SELECT username, role, password_hash FROM users_rbac WHERE username = ? AND enabled = TRUE",
                [username.strip()],
            ).fetchone()
        if not row:
            return None
        if verify_password(password, str(row[2])):
            return {"username": str(row[0]), "role": str(row[1])}
        return None

    @staticmethod
    def has_permission(user_role: str, required_role: str) -> bool:
        return ROLE_RANK.get(user_role, 0) >= ROLE_RANK.get(required_role, 99)

    def has_any_users(self) -> bool:
        if not self.db_path.exists():
            return False
        with scoped_connection(self.db_path, read_only=True, timeout=3.0) as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'users_rbac'"
            ).fetchone()
            if not row or int(row[0]) == 0:
                return False
            cnt = conn.execute("SELECT COUNT(*) FROM users_rbac WHERE enabled = TRUE").fetchone()
            return bool(cnt and int(cnt[0]) > 0)

    def log_audit_event(
        self,
        *,
        actor: str,
        role: str,
        action: str,
        resource: str,
        status: str,
        correlation_id: Optional[str] = None,
        details: Optional[dict[str, Any]] = None,
    ) -> str:
        eid = f"aud_{uuid.uuid4().hex[:12]}"
        with scoped_connection(self.db_path, read_only=False, timeout=5.0) as conn:
            initialize_schema(conn)
            conn.execute(
                """
                INSERT INTO audit_events (event_id, actor, role, action, resource, correlation_id, status, details_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [eid, actor, role, action, resource, correlation_id or "", status, json.dumps(details or {}, default=str)],
            )
        return eid
