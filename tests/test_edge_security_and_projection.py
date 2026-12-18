"""Security regression tests for Cloudflare Edge hardening, proxy RBAC isolation, and sanitized public projections."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import time
import tomllib

from fastapi.testclient import TestClient
import pytest

from core.ingest import make_synthetic_history, normalize_records
from core.validation import validate_records
from database.connection import scoped_connection
from database.repository import save_import_batch, save_records
from database.schema import initialize_schema
from operations.auth import RBACManager, evaluate_studio_request_access, verify_cf_access_jwt
from operations.parameters import ParameterManager
from services.edge_publisher import build_sanitized_public_snapshot, sign_edge_payload, verify_edge_signature
from services.fetcher import WinGoDataFetcher


def _seed_db(db_path: Path, n: int = 80) -> None:
    raw = make_synthetic_history(n=n, seed=42, channel_id="synthetic_rng")
    norm, _ = normalize_records(raw)
    clean, _, _ = validate_records(norm)
    with scoped_connection(db_path, read_only=False) as conn:
        initialize_schema(conn)
        save_import_batch(
            conn,
            import_id="imp_edge_sec",
            filename="seed.csv",
            rows_total=len(raw),
            rows_valid=len(clean),
            rows_excluded=0,
            source_type="synthetic",
            channel_id="synthetic_rng",
        )
        save_records(conn, clean_df=clean, import_id="imp_edge_sec")


def _b64u(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _gen_prime(seed: int, bits: int = 512) -> int:
    rng = hashlib.sha256(str(seed).encode()).digest()
    cand = int.from_bytes((rng * ((bits // 256) + 1))[: bits // 8], "big")
    cand |= (1 << (bits - 1)) | 1
    while True:
        # Deterministic Miller-Rabin primality test
        d = cand - 1
        r = 0
        while d % 2 == 0:
            d //= 2
            r += 1
        for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
            x = pow(a, d, cand)
            if x == 1 or x == cand - 1:
                continue
            for _ in range(r - 1):
                x = pow(x, 2, cand)
                if x == cand - 1:
                    break
            else:
                break
        else:
            return cand
        cand += 2


def _make_test_rsa_token(claims: dict[str, object], *, kid: str = "k1") -> tuple[str, list[dict[str, str]]]:
    """Generate deterministic 1024-bit RSA JWK and RS256-signed JWT using pure stdlib."""
    p = _gen_prime(101, 512)
    q = _gen_prime(202, 512)
    n = p * q
    e = 65537
    d = pow(e, -1, (p - 1) * (q - 1))
    n_bytes = n.to_bytes((n.bit_length() + 7) // 8, "big")
    e_bytes = e.to_bytes((e.bit_length() + 7) // 8, "big")
    jwk = {"kty": "RSA", "kid": kid, "n": _b64u(n_bytes), "e": _b64u(e_bytes)}

    hdr_b64 = _b64u(json.dumps({"alg": "RS256", "kid": kid, "typ": "JWT"}).encode("utf-8"))
    pld_b64 = _b64u(json.dumps(claims).encode("utf-8"))
    signing_input = f"{hdr_b64}.{pld_b64}".encode("ascii")

    prefix = bytes.fromhex("3031300d060960864801650304020105000420")
    t = prefix + hashlib.sha256(signing_input).digest()
    k = len(n_bytes)
    ps_len = k - len(t) - 3
    em = b"\x00\x01" + (b"\xff" * ps_len) + b"\x00" + t
    sig_int = pow(int.from_bytes(em, "big"), d, n)
    sig_b64 = _b64u(sig_int.to_bytes(k, "big"))
    return f"{hdr_b64}.{pld_b64}.{sig_b64}", [jwk]


def test_fastapi_blocks_proxy_loopback_admin_bypass_and_hardened_docs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from api.server import create_app

    dbp = tmp_path / "edge_proxy.duckdb"
    _seed_db(dbp)
    pm = ParameterManager(dbp)
    # Deliberately leave auth_required at False default to test fail-closed proxy defense
    assert pm.get("operations", "auth_required") is False

    rbac = RBACManager(dbp)
    viewer = rbac.create_or_update_user("edge_viewer", "Viewer", password="viewer-password")
    fetcher = WinGoDataFetcher(interval=1.0, mode="simulation", db_path=dbp, queue_path=tmp_path / "q.sqlite", sync_clock=False)

    monkeypatch.setenv("WINGO_PUBLIC_HARDENED", "1")
    monkeypatch.setenv("WINGO_TUNNEL_SHARED_SECRET", "tun-secret-999")

    app = create_app(db_path=dbp, fetcher=fetcher, param_manager=pm, rbac_manager=rbac, rate_limit_per_min=10)
    client = TestClient(app)

    # OpenAPI / Swagger disabled in hardened mode
    assert client.get("/docs").status_code == 404
    assert client.get("/openapi.json").status_code == 404

    # Even without proxy headers, hardened mode forbids implicit Admin on local client
    assert client.get("/api/v1/system/status").status_code == 401
    assert client.get("/metrics").status_code == 401

    # Proxy header without valid shared tunnel secret -> 403
    assert client.get("/api/v1/public/projection", headers={"CF-Connecting-IP": "198.51.100.10"}).status_code == 403

    # Fresh app with tight rate limit (2/min) to verify per-CF-Connecting-IP isolation
    app_rl = create_app(db_path=dbp, fetcher=fetcher, param_manager=pm, rbac_manager=rbac, rate_limit_per_min=2)
    client_rl = TestClient(app_rl)

    # Valid tunnel secret + distinct CF-Connecting-IPs have isolated rate limiters
    ip1_hdrs = {
        "Authorization": f"Bearer {viewer['api_token']}",
        "X-WinGo-Tunnel-Secret": "tun-secret-999",
        "CF-Connecting-IP": "203.0.113.10",
    }
    ip2_hdrs = {
        "Authorization": f"Bearer {viewer['api_token']}",
        "X-WinGo-Tunnel-Secret": "tun-secret-999",
        "CF-Connecting-IP": "203.0.113.20",
    }
    assert client_rl.get("/api/v1/public/projection", headers=ip1_hdrs).status_code == 200
    assert client_rl.get("/api/v1/public/projection", headers=ip1_hdrs).status_code == 200
    # 3rd request from IP 1 hits rate limit (2/min), while IP 2 remains unaffected
    assert client_rl.get("/api/v1/public/projection", headers=ip1_hdrs).status_code == 429
    res_ip2 = client_rl.get("/api/v1/public/projection", headers=ip2_hdrs)
    assert res_ip2.status_code == 200
    assert "next_1_summary" in res_ip2.json()

    # Viewer cannot reach Admin Kill Switch even through valid tunnel
    assert client_rl.post("/api/v1/system/kill", headers=ip2_hdrs).status_code == 403


def test_sanitized_public_snapshot_strips_secrets_and_internals() -> None:
    raw_snap = {
        "generated_at_ist": "2026-12-05 23:10:00 IST (UTC+05:30)",
        "clock": {
            "period": "20261205100050101",
            "countdown_s": 18,
            "phase": "OPEN",
            "source_endpoint": "https://secret-upstream.example.com/api",
        },
        "gpu_live_report": {
            "device_name": "RTX 3050 SECRET HARDWARE",
            "markov_alpha": 1.25,
        },
        "forecast": {
            "next_1": {
                "period": "20261205100050101",
                "expected_draw_time_ist": "2026-12-05 23:10:30 IST",
                "predicted_size": "Big",
                "predicted_color": "Green",
                "top3_digits": [7, 9, 5],
                "confidence_tier": "A+ Tier (High Edge)",
                "predicted_size_prob": 0.7421,
                "kelly_staking": {"quarter_kelly": 0.08, "recommended_stake_units": 500},
                "reference_details": {"model_votes": [{"family": "deep_resnet", "vote": "Big"}]},
            },
            "sniper_pareto_gate": {"conviction_tier": "SNIPER", "bankroll_inr": 250000},
            "target_website": "https://yaarwin-secret.example.com",
            "telegram_bot_token": "123456:SECRET_TG_TOKEN",
        },
    }
    draws = [
        {"period": "20261205100050100", "number": 7, "big_small": "Big", "colors": "green", "raw_payload": "INTERNAL"},
        {"period": "20261205100050099", "number": 0, "big_small": "Small", "colors": "red|violet"},
    ]
    scorecard = {
        "total_audited": 150,
        "size_accuracy_pct": 54.5,
        "color_accuracy_pct": 43.2,
        "top3_accuracy_pct": 33.1,
        "unit_profit_factor": 99.9,
        "recent_chips": [{"period": "100", "predicted_size": "Big", "hit": True, "unit_pnl": 0.96}],
    }
    pub = build_sanitized_public_snapshot(raw_snap, recent_draws=draws, scorecard_summary=scorecard)
    dumped = json.dumps(pub)

    assert pub["schema_version"] == 1
    assert pub["next_1_summary"]["predicted_size"] == "Big"
    assert pub["next_1_summary"]["top3_digits"] == [7, 9, 5]
    assert pub["next_1_summary"]["conviction_tier"] == "SNIPER"
    assert len(pub["recent_draws"]) == 2
    assert pub["scorecard"]["total_audited"] == 150

    for forbidden in (
        "secret-upstream",
        "yaarwin-secret",
        "SECRET_TG_TOKEN",
        "RTX 3050",
        "model_votes",
        "deep_resnet",
        "kelly_staking",
        "bankroll_inr",
        "250000",
        "markov_alpha",
        "unit_profit_factor",
        "unit_pnl",
        "raw_payload",
    ):
        assert forbidden not in dumped


def test_edge_hmac_signing_and_replay_window() -> None:
    payload = b'{"period":"123","predicted_size":"Big"}'
    secret = "edge-hmac-secret-test"
    now = 1765000000
    ts, sig = sign_edge_payload(payload, secret, timestamp=now)
    assert ts == str(now)
    assert verify_edge_signature(payload, secret, sig, max_skew_s=60.0, now_ts=now + 10)
    assert not verify_edge_signature(payload, secret, sig, max_skew_s=60.0, now_ts=now + 120)
    assert not verify_edge_signature(b'{"tampered":true}', secret, sig, max_skew_s=60.0, now_ts=now)


def test_streamlit_config_binds_loopback_and_access_jwt_guard() -> None:
    cfg_path = Path(__file__).resolve().parents[1] / ".streamlit" / "config.toml"
    cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["server"]["address"] == "127.0.0.1"
    assert cfg["server"]["enableXsrfProtection"] is True

    # Loopback access without forwarding headers succeeds for local dev/AppTest
    ok_local, _ = evaluate_studio_request_access({"Host": "127.0.0.1:8501"}, require_access=False)
    assert ok_local is True

    # Remote / tunneled host fails closed without valid Cloudflare Access JWT
    ok_missing, _ = evaluate_studio_request_access(
        {"Host": "studio.example.com", "CF-Connecting-IP": "198.51.100.5"},
        team_domain="https://myteam.cloudflareaccess.com",
        expected_aud="aud-studio-123",
        allowed_emails={"owner@example.com"},
    )
    assert ok_missing is False

    now = time.time()
    good_tok, jwks = _make_test_rsa_token(
        {
            "iss": "https://myteam.cloudflareaccess.com",
            "aud": ["aud-studio-123"],
            "email": "owner@example.com",
            "exp": int(now + 300),
            "nbf": int(now - 10),
        }
    )
    assert (
        verify_cf_access_jwt(
            good_tok,
            team_domain="https://myteam.cloudflareaccess.com",
            expected_aud="aud-studio-123",
            allowed_emails={"owner@example.com"},
            jwks_keys=jwks,
            now_ts=now,
        )
        is not None
    )

    ok_remote, ident = evaluate_studio_request_access(
        {"Host": "studio.example.com", "Cf-Access-Jwt-Assertion": good_tok},
        team_domain="https://myteam.cloudflareaccess.com",
        expected_aud="aud-studio-123",
        allowed_emails={"owner@example.com"},
        jwks_keys=jwks,
    )
    assert ok_remote is True and ident == "owner@example.com"

    # Non-owner email rejected even with valid RSA signature
    other_tok, jwks2 = _make_test_rsa_token(
        {
            "iss": "https://myteam.cloudflareaccess.com",
            "aud": ["aud-studio-123"],
            "email": "random@attacker.com",
            "exp": int(now + 300),
        }
    )
    ok_bad_email, _ = evaluate_studio_request_access(
        {"Host": "studio.example.com", "Cf-Access-Jwt-Assertion": other_tok},
        team_domain="https://myteam.cloudflareaccess.com",
        expected_aud="aud-studio-123",
        allowed_emails={"owner@example.com"},
        jwks_keys=jwks2,
    )
    assert ok_bad_email is False

    # Empty allowed_emails must fail closed on remote hosts
    ok_empty_allowlist, _ = evaluate_studio_request_access(
        {"Host": "studio.example.com", "Cf-Access-Jwt-Assertion": good_tok},
        team_domain="https://myteam.cloudflareaccess.com",
        expected_aud="aud-studio-123",
        allowed_emails=set(),
        jwks_keys=jwks,
    )
    assert ok_empty_allowlist is False

    # IPv6 bracketed loopback must be recognized as loopback when not forced
    ok_ipv6, ident_ipv6 = evaluate_studio_request_access(
        {"Host": "[::1]:8501"},
        require_access=False,
    )
    assert ok_ipv6 is True and ident_ipv6 == "local_loopback"

    # Spoofed localhost Host header with non-loopback peer IP must fail closed
    ok_spoof, _ = evaluate_studio_request_access(
        {"Host": "localhost:8501"},
        client_host="203.0.113.5",
        require_access=False,
    )
    assert ok_spoof is False


def test_telegram_broadcast_control_endpoints_rbac_and_sanitization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import services.alert_dispatcher as ad
    from api.server import create_app

    cfg_file = tmp_path / "notifications_config.json"
    monkeypatch.setattr(ad, "CONFIG_PATH", cfg_file)
    monkeypatch.setenv("WINGO_PUBLIC_HARDENED", "1")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "999999999:SECRET_TEST_TOKEN_DO_NOT_LEAK")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "123456789")

    dbp = tmp_path / "tg_api.duckdb"
    _seed_db(dbp)
    rbac = RBACManager(dbp)
    viewer = rbac.create_or_update_user("tg_viewer", "Viewer", password="v-pw")
    operator = rbac.create_or_update_user("tg_operator", "Operator", password="o-pw")
    fetcher = WinGoDataFetcher(interval=1.0, mode="simulation", db_path=dbp, queue_path=tmp_path / "q.sqlite", sync_clock=False)

    app = create_app(db_path=dbp, fetcher=fetcher, rbac_manager=rbac)
    client = TestClient(app)

    assert client.get("/api/v1/telegram/status").status_code == 401
    st_r = client.get(
        "/api/v1/telegram/status",
        headers={"Authorization": f"Bearer {viewer['api_token']}"},
    )
    assert st_r.status_code == 200
    body = st_r.json()
    assert "SECRET_TEST_TOKEN" not in st_r.text
    assert body["bot_handle"] == "@MyWinGoSniperBot"

    assert (
        client.post(
            "/api/v1/telegram/toggle",
            json={"enabled": False},
            headers={"Authorization": f"Bearer {viewer['api_token']}"},
        ).status_code
        == 403
    )

    t_r = client.post(
        "/api/v1/telegram/toggle",
        json={"enabled": False},
        headers={"Authorization": f"Bearer {operator['api_token']}"},
    )
    assert t_r.status_code == 200
    assert t_r.json()["enabled"] is False

    m_r = client.post(
        "/api/v1/telegram/mode",
        json={"mode": "sniper_only"},
        headers={"Authorization": f"Bearer {operator['api_token']}"},
    )
    assert m_r.status_code == 200
    assert m_r.json()["mode"] == "sniper_only"

    # Viewer must not trigger live retraining or GPU mode override via query params
    assert (
        client.get(
            "/api/v1/forecast/live?refresh=true",
            headers={"Authorization": f"Bearer {viewer['api_token']}"},
        ).status_code
        == 403
    )
    assert (
        client.get(
            "/api/v1/forecast/live?gpu_mode=pro",
            headers={"Authorization": f"Bearer {viewer['api_token']}"},
        ).status_code
        == 403
    )

    # Cross-origin mutation on loopback fallback must be rejected (403)
    monkeypatch.setenv("WINGO_PUBLIC_HARDENED", "0")
    local_app = create_app(db_path=dbp, fetcher=fetcher, rbac_manager=rbac)
    local_client = TestClient(local_app)
    assert (
        local_client.post(
            "/api/v1/system/stop-all",
            headers={"Origin": "https://evil.example"},
        ).status_code
        == 403
    )
    assert (
        local_client.post(
            "/api/v1/system/kill",
            headers={"Sec-Fetch-Site": "cross-site"},
        ).status_code
        == 403
    )
