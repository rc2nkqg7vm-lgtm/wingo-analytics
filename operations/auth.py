"""RBAC Authentication, Password/Token Hashing, and Security Audit Logger."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import threading
import time
from typing import Any, Optional
import uuid

import httpx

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
            rows = conn.execute(
                "SELECT username, role FROM users_rbac WHERE api_token_hash = ? AND enabled = TRUE",
                [thash],
            ).fetchall()
            row = rows[0] if rows else None
        if not row:
            return None
        return {"username": str(row[0]), "role": str(row[1])}

    def authenticate_password(self, username: str, password: str) -> Optional[dict[str, str]]:
        if not self.db_path.exists():
            return None
        with scoped_connection(self.db_path, read_only=True, timeout=5.0) as conn:
            rows = conn.execute(
                "SELECT username, role, password_hash FROM users_rbac WHERE username = ? AND enabled = TRUE",
                [username.strip()],
            ).fetchall()
            row = rows[0] if rows else None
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
            tbl_rows = conn.execute(
                "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'users_rbac'"
            ).fetchall()
            row = tbl_rows[0] if tbl_rows else None
            if not row or int(row[0]) == 0:
                return False
            cnt_rows = conn.execute("SELECT COUNT(*) FROM users_rbac WHERE enabled = TRUE").fetchall()
            cnt = cnt_rows[0] if cnt_rows else None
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


# ------------------------------------------------------------------
# Cloudflare Zero Trust Access (RS256 JWKS Verification via Stdlib)
# ------------------------------------------------------------------

_PKCS1_SHA256_PREFIX = bytes.fromhex("3031300d060960864801650304020105000420")
_JWKS_CACHE: dict[str, tuple[float, list[dict[str, Any]]]] = {}
_JWKS_LOCK = threading.RLock()


def _b64url_decode(segment: str) -> bytes:
    pad = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + pad)


def verify_rs256_jwk(signing_input: bytes, signature: bytes, jwk: dict[str, Any]) -> bool:
    """Verify RSASSA-PKCS1-v1_5 (SHA-256) signature against an RSA JWK using Python stdlib."""
    if jwk.get("kty") != "RSA" or "n" not in jwk or "e" not in jwk:
        return False
    try:
        n_bytes = _b64url_decode(str(jwk["n"]))
        e_bytes = _b64url_decode(str(jwk["e"]))
        n_int = int.from_bytes(n_bytes, "big")
        e_int = int.from_bytes(e_bytes, "big")
        k = len(n_bytes)
        if n_int <= 0 or e_int <= 1 or len(signature) != k or k < 64:
            return False
        sig_int = int.from_bytes(signature, "big")
        if sig_int >= n_int:
            return False
        em = pow(sig_int, e_int, n_int).to_bytes(k, "big")
        t = _PKCS1_SHA256_PREFIX + hashlib.sha256(signing_input).digest()
        ps_len = k - len(t) - 3
        if ps_len < 8:
            return False
        expected = b"\x00\x01" + (b"\xff" * ps_len) + b"\x00" + t
        return hmac.compare_digest(em, expected)
    except Exception:
        return False


def _fetch_cf_access_jwks(team_domain: str, *, ttl_s: float = 300.0) -> list[dict[str, Any]]:
    clean_domain = team_domain.strip().rstrip("/")
    if not clean_domain:
        return []
    now_m = time.monotonic()
    with _JWKS_LOCK:
        cached = _JWKS_CACHE.get(clean_domain)
        if cached and (now_m - cached[0]) < ttl_s:
            return cached[1]
    certs_url = f"{clean_domain}/cdn-cgi/access/certs"
    resp = httpx.get(certs_url, timeout=4.0, trust_env=False)
    resp.raise_for_status()
    keys = resp.json().get("keys") or []
    if isinstance(keys, list) and keys:
        with _JWKS_LOCK:
            _JWKS_CACHE[clean_domain] = (now_m, keys)
        return keys
    return []


def verify_cf_access_jwt(
    token: str,
    *,
    team_domain: str,
    expected_aud: str,
    allowed_emails: Optional[set[str]] = None,
    jwks_keys: Optional[list[dict[str, Any]]] = None,
    now_ts: Optional[float] = None,
) -> Optional[dict[str, Any]]:
    """Validate Cloudflare Access Cf-Access-Jwt-Assertion header strictly."""
    if not token or not team_domain or not expected_aud:
        return None
    parts = token.strip().split(".")
    if len(parts) != 3:
        return None
    try:
        hdr = json.loads(_b64url_decode(parts[0]).decode("utf-8"))
        claims = json.loads(_b64url_decode(parts[1]).decode("utf-8"))
        sig = _b64url_decode(parts[2])
    except Exception:
        return None

    if hdr.get("alg") != "RS256":
        return None
    clean_team = team_domain.strip().rstrip("/")
    iss = str(claims.get("iss") or "").strip().rstrip("/")
    if iss != clean_team:
        return None

    raw_aud = claims.get("aud")
    aud_list = raw_aud if isinstance(raw_aud, list) else [raw_aud]
    if expected_aud not in [str(a) for a in aud_list if a]:
        return None

    try:
        cur_now = time.time() if now_ts is None else float(now_ts)
        exp = float(claims.get("exp") or 0.0)
        nbf = float(claims.get("nbf") or 0.0)
    except (TypeError, ValueError):
        return None
    if exp <= cur_now - 30.0 or (nbf and cur_now + 30.0 < nbf):
        return None

    if allowed_emails:
        email = str(claims.get("email") or "").strip().lower()
        if not email or email not in {e.strip().lower() for e in allowed_emails if e.strip()}:
            return None

    keys = jwks_keys if jwks_keys is not None else _fetch_cf_access_jwks(clean_team)
    kid = str(hdr.get("kid") or "")
    candidates = [k for k in keys if str(k.get("kid") or "") == kid] if kid else keys
    if not candidates:
        return None
    signing_input = f"{parts[0]}.{parts[1]}".encode("ascii")
    for k in candidates:
        if verify_rs256_jwk(signing_input, sig, k):
            return claims
    return None


def evaluate_studio_request_access(
    headers: dict[str, str],
    *,
    client_host: Optional[str] = None,
    require_access: Optional[bool] = None,
    team_domain: Optional[str] = None,
    expected_aud: Optional[str] = None,
    allowed_emails: Optional[set[str]] = None,
    jwks_keys: Optional[list[dict[str, Any]]] = None,
) -> tuple[bool, str]:
    """Fail-closed Studio guard: allow direct loopback only unless Access/tunnel headers require JWT."""
    norm = {str(k).lower(): str(v) for k, v in (headers or {}).items()}
    host_hdr = norm.get("host", "").strip().lower()
    if host_hdr.startswith("["):
        raw_host = host_hdr[1:].split("]", 1)[0]
    else:
        raw_host = host_hdr.split(":")[0].strip()
    proxy_headers = (
        "cf-connecting-ip",
        "cf-ray",
        "x-forwarded-for",
        "x-forwarded-host",
        "x-forwarded-proto",
        "x-real-ip",
        "forwarded",
        "cf-access-jwt-assertion",
    )
    has_proxy_hdr = any(bool(norm.get(h)) for h in proxy_headers)
    remote_host = bool(raw_host) and raw_host not in {"127.0.0.1", "localhost", "::1"}
    remote_peer = client_host is not None and str(client_host).strip().lower() not in {"127.0.0.1", "localhost", "::1"}
    # WINGO_PUBLIC_HARDENED governs FastAPI tunnel auth, not local loopback Streamlit;
    # Studio Access is enforced whenever WINGO_REQUIRE_CF_ACCESS=1, proxy headers are present, or Host/peer is non-loopback.
    enforced = (
        (os.environ.get("WINGO_REQUIRE_CF_ACCESS", "0") == "1")
        if require_access is None
        else bool(require_access)
    )

    # Fail closed if headers are empty and peer address wasn't explicitly confirmed loopback
    missing_identity = not raw_host and client_host is None
    if not enforced and not has_proxy_hdr and not remote_host and not remote_peer and not missing_identity:
        return True, "local_loopback"

    t_domain = (team_domain if team_domain is not None else os.environ.get("WINGO_CF_TEAM_DOMAIN", "")).strip()
    t_aud = (expected_aud if expected_aud is not None else os.environ.get("WINGO_CF_ACCESS_AUD", "")).strip()
    if allowed_emails is None:
        raw_emails = os.environ.get("WINGO_OWNER_EMAIL", "")
        email_set = {e.strip().lower() for e in raw_emails.split(",") if e.strip()}
    else:
        email_set = {e.strip().lower() for e in allowed_emails if e.strip()}

    jwt_tok = norm.get("cf-access-jwt-assertion", "").strip()
    if not jwt_tok or not t_domain or not t_aud or not email_set:
        return False, "Missing Cloudflare Access JWT, team/aud configuration, or WINGO_OWNER_EMAIL allowlist."

    claims = verify_cf_access_jwt(
        jwt_tok,
        team_domain=t_domain,
        expected_aud=t_aud,
        allowed_emails=email_set,
        jwks_keys=jwks_keys,
    )
    if claims is None:
        return False, "Invalid, expired, or unauthorized Cloudflare Access JWT."
    return True, str(claims.get("email") or "cf_access_verified")
