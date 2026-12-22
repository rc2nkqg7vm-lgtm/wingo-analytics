"""Regression tests for Phase 1–5 audit fixes (sidecar auth, Sniper consensus, scorecard purity, WAL sig, feature invariance)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ml.features import build_causal_feature_matrix
from ml.hedging_engine import compute_dual_leg_hedge
from ml.live_predictor import compute_sniper_optimization
from ml.scorecard import PredictionScorecardLedger
from operations.auth import evaluate_studio_request_access, verify_cf_access_jwt
from operations.parameters import ParameterManager
from services.edge_publisher import EdgeSnapshotPublisher, build_sanitized_public_snapshot
from services.ml_sidecar import MLSidecarHandler


def _make_handler(path: str, headers: dict[str, str], body: bytes = b"") -> tuple[MLSidecarHandler, dict[str, object]]:
    captured: dict[str, object] = {}
    handler = MLSidecarHandler.__new__(MLSidecarHandler)
    handler.path = path
    handler.headers = headers  # type: ignore[assignment]
    handler.rfile = io.BytesIO(body)
    handler.wfile = io.BytesIO()
    handler._send_json = lambda code, payload: captured.update({"status": code, "payload": payload})  # type: ignore[method-assign]
    return handler, captured


def test_ml_sidecar_fails_closed_without_secret_and_blocks_csrf(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WINGO_ML_SIDECAR_SECRET", raising=False)
    monkeypatch.delenv("WINGO_ML_SIDECAR_ALLOW_INSECURE", raising=False)
    h, out = _make_handler("/health?check=1", {})
    h.do_GET()
    assert out["status"] == 403

    monkeypatch.setenv("WINGO_ML_SIDECAR_SECRET", "s3cr3t-test")
    h_bad, out_bad = _make_handler("/health", {"X-WinGo-Sidecar-Secret": "wrong"})
    h_bad.do_GET()
    assert out_bad["status"] == 403

    h_csrf, out_csrf = _make_handler(
        "/training/jobs/abc/cancel",
        {"X-WinGo-Sidecar-Secret": "s3cr3t-test", "Origin": "https://evil.example"},
    )
    h_csrf.do_POST()
    assert out_csrf["status"] == 403

    h_ctype, out_ctype = _make_handler(
        "/models/benchmark",
        {
            "X-WinGo-Sidecar-Secret": "s3cr3t-test",
            "Content-Length": "2",
            "Content-Type": "text/plain",
        },
        body=b"{}",
    )
    h_ctype.do_POST()
    assert out_ctype["status"] == 400


def test_sniper_consensus_excludes_unfitted_markov_echo_votes() -> None:
    votes = [
        {"family_id": "m1", "call_size": "Big", "is_fitted": True},
        {"family_id": "m2", "call_size": "Small", "is_fitted": True},
    ] + [
        {"family_id": f"unfitted_{i}", "call_size": "Big", "is_fitted": False}
        for i in range(19)
    ]
    res = compute_sniper_optimization(
        next_1={"predicted_size": "Big", "predicted_size_prob": 0.62, "predicted_color": "Red"},
        model_votes=votes,
        live_patterns={},
    )
    assert res["total_models_voting"] == 2
    assert res["model_agreement_count"] == 1
    assert res["model_agreement_pct"] == 50.0


def test_scorecard_excludes_synthetic_backfill_by_default(tmp_path: Path) -> None:
    ledger = PredictionScorecardLedger(storage_path=tmp_path / "sc.json")
    rows = [
        {"period": f"2026122010005{1000 + i:04d}", "number": (i * 3) % 10, "big_small": "Big" if (i * 3) % 10 >= 5 else "Small", "colors": "red"}
        for i in range(40)
    ]
    summary_live = ledger.audit_settled_records(rows)
    assert summary_live["total_audited"] == 0

    summary_bt = ledger.audit_settled_records(rows, include_synthetic_backfill=True)
    assert summary_bt["total_audited"] > 0


def test_edge_publisher_reads_pred_chip_field_and_hedging_headline(monkeypatch: pytest.MonkeyPatch) -> None:
    snap = build_sanitized_public_snapshot(
        {"generated_at_ist": "2026-12-22 10:00:00 IST", "horizon": []},
        scorecard_summary={
            "total_audited": 5,
            "size_accuracy_pct": 60.0,
            "recent_chips": [{"period": "0101", "pred": "Small", "hit": True}],
        },
    )
    assert snap["scorecard"]["recent_chips"][0]["predicted_size"] == "Small"

    hedge = compute_dual_leg_hedge(
        {
            "predicted_size": "Big",
            "predicted_size_prob": 0.6,
            "predicted_color": "Red",
            "predicted_color_prob": 0.55,
            "top3_digits": [8, 6, 9],
        },
        base_stake=100.0,
    )
    assert "strategy_headline" in hedge and "Big" in hedge["strategy_headline"]

    calls: list[bytes] = []

    def _fake_post(*args, **kwargs):  # type: ignore[no-untyped-def]
        calls.append(kwargs.get("content", b""))
        return SimpleNamespace(status_code=200)

    monkeypatch.setattr("services.edge_publisher.httpx.post", _fake_post)
    monkeypatch.setenv("WINGO_EDGE_MIN_PUBLISH_INTERVAL_S", "90")
    pub = EdgeSnapshotPublisher(publish_url="https://edge.example.com/internal/publish", hmac_secret="unit-secret-123456")
    assert pub.publish_sync({"generated_at_ist": "t1", "horizon": []}) is True
    assert pub.publish_sync({"generated_at_ist": "t2", "horizon": []}) is True
    assert len(calls) == 1  # content-hash deduplicated


def test_studio_guard_fails_closed_on_empty_headers_and_unknown_kid() -> None:
    ok_empty, _ = evaluate_studio_request_access({}, require_access=False)
    assert ok_empty is False

    # Unknown kid must not fall back to verifying against unrelated keys
    token_hdr = "eyJhbGciOiJSUzI1NiIsImtpZCI6InVua25vd24ta2lkIn0"
    payload = "eyJlbWFpbCI6Im93bmVyQGV4YW1wbGUuY29tIiwiZXhwIjo5OTk5OTk5OTk5fQ"
    fake_jwt = f"{token_hdr}.{payload}.AAAA"
    assert (
        verify_cf_access_jwt(
            fake_jwt,
            team_domain="https://myteam.cloudflareaccess.com",
            expected_aud="aud-1",
            allowed_emails={"owner@example.com"},
            jwks_keys=[{"kid": "other-kid", "kty": "RSA", "n": "AQAB", "e": "AQAB"}],
        )
        is None
    )


def test_parameter_manager_sig_includes_wal_file(tmp_path: Path) -> None:
    dbp = tmp_path / "wal_test.duckdb"
    dbp.write_bytes(b"db")
    pm = ParameterManager(dbp)
    sig_no_wal = pm._compute_db_sig()
    assert sig_no_wal is not None and sig_no_wal[2:] == (0, 0)

    walp = tmp_path / "wal_test.duckdb.wal"
    walp.write_bytes(b"wal-bytes")
    sig_with_wal = pm._compute_db_sig()
    assert sig_with_wal is not None and sig_with_wal[3] == 9
    assert sig_with_wal != sig_no_wal


def test_causal_features_positional_cyclic_invariant_across_slice_lengths() -> None:
    base = 100
    rows = [
        {
            "channel_id": "wingo_30s",
            "period": f"2026122010005{base + i:04d}",
            "number": int((i * 7 + 3) % 10),
            "big_small": "Big" if ((i * 7 + 3) % 10) >= 5 else "Small",
            "colors": "red" if ((i * 7 + 3) % 10) % 2 == 0 else "green",
        }
        for i in range(420)
    ]
    df_full = pd.DataFrame(rows)
    df_tail = df_full.tail(200).reset_index(drop=True)
    X_full, _, _, _, _ = build_causal_feature_matrix(df_full)
    X_tail, _, _, _, _ = build_causal_feature_matrix(df_tail)
    for col in ("seq_mod_10", "seq_mod_2", "fourier_sin_1", "fourier_cos_1"):
        assert np.isclose(float(X_full[col].iloc[-1]), float(X_tail[col].iloc[-1]))
    assert json.loads(json.dumps({"ok": True}))["ok"] is True
