"""Sanitized Public Edge Snapshot Builder & HMAC-Signed Cloudflare KV Publisher.

Constructs a strictly allowlisted public projection from WinGo Live forecasts and
draw history, stripping all 24-model internal votes, Markov constants, bankroll/stake
ladders, upstream API URLs, Telegram tokens, and host/GPU telemetry before publishing
to Cloudflare Workers Edge KV.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import hmac
import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Optional

import httpx

from ml.scorecard import PredictionScorecardLedger
from time_service.clock import IST_DISPLAY_LABEL, format_ist_timestamp

logger = logging.getLogger(__name__)


def _normalize_color_label(raw_color: Any, number: Optional[int] = None) -> str:
    txt = str(raw_color or "").strip()
    if txt:
        return txt
    if number is not None:
        if number == 0:
            return "Red|Violet"
        if number == 5:
            return "Green|Violet"
        return "Red" if number % 2 == 0 else "Green"
    return "Green"


def build_sanitized_public_snapshot(
    snapshot: Optional[dict[str, Any]],
    *,
    recent_draws: Optional[list[dict[str, Any]]] = None,
    scorecard_summary: Optional[dict[str, Any]] = None,
    clock_sync: Optional[dict[str, Any]] = None,
    max_draws: int = 30,
) -> dict[str, Any]:
    """Produce a minimal allowlisted public payload safe for unauthenticated edge viewers."""
    snap = snapshot if isinstance(snapshot, dict) else {}
    forecast = snap.get("forecast") if isinstance(snap.get("forecast"), dict) else {}
    raw_clock = clock_sync if isinstance(clock_sync, dict) else (snap.get("clock") or {})
    if not isinstance(raw_clock, dict):
        raw_clock = {}

    countdown_val = raw_clock.get("countdown_s")
    if countdown_val is None:
        countdown_val = raw_clock.get("remaining_seconds", 0)
    try:
        countdown_s = max(0, min(300, int(round(float(countdown_val or 0)))))
    except (TypeError, ValueError):
        countdown_s = 0

    phase_raw = str(raw_clock.get("phase") or ("LOCKED" if countdown_s <= 5 else "OPEN")).upper()
    clock_out = {
        "period": str(raw_clock.get("period") or raw_clock.get("current_period") or ""),
        "countdown_s": countdown_s,
        "phase": phase_raw if phase_raw in {"OPEN", "LOCKED", "SETTLING"} else "OPEN",
        "server_time_ist": str(
            raw_clock.get("server_time_ist")
            or raw_clock.get("timestamp_ist")
            or format_ist_timestamp(datetime.now(timezone.utc))
        ),
    }

    sanitized_draws: list[dict[str, Any]] = []
    for row in list(recent_draws or [])[-max(1, int(max_draws)) :]:
        if not isinstance(row, dict):
            continue
        try:
            num = int(row["number"])
        except (KeyError, TypeError, ValueError):
            continue
        size_lbl = str(row.get("big_small") or ("Big" if num >= 5 else "Small"))
        sanitized_draws.append(
            {
                "period": str(row.get("period") or ""),
                "number": num,
                "big_small": size_lbl,
                "color": _normalize_color_label(row.get("colors") or row.get("color"), num),
            }
        )

    next1_raw = forecast.get("next_1")
    next1_out: Optional[dict[str, Any]] = None
    if isinstance(next1_raw, dict) and next1_raw.get("period"):
        sniper_gate = forecast.get("sniper_pareto_gate")
        gate_tier = (
            str(sniper_gate.get("conviction_tier") or "")
            if isinstance(sniper_gate, dict)
            else ""
        )
        raw_tier = gate_tier or str(next1_raw.get("confidence_tier") or "MODERATE")
        tier_upper = raw_tier.upper()
        if "SNIPER" in tier_upper or "A+" in tier_upper or "HIGH" in tier_upper:
            public_tier = "SNIPER"
        elif "ABSTAIN" in tier_upper or "STANDBY" in tier_upper or "C TIER" in tier_upper:
            public_tier = "MODERATE"
        else:
            public_tier = "HIGH" if "A TIER" in tier_upper else "MODERATE"

        top3: list[int] = []
        for d in list(next1_raw.get("top3_digits") or next1_raw.get("top_3_digits") or [])[:3]:
            try:
                raw_d = d.get("digit") if isinstance(d, dict) else d
                d_int = int(raw_d)  # type: ignore[arg-type]
                if 0 <= d_int <= 9:
                    top3.append(d_int)
            except (TypeError, ValueError):
                continue

        next1_out = {
            "target_period": str(next1_raw.get("period") or ""),
            "expected_draw_time_ist": str(next1_raw.get("expected_draw_time_ist") or ""),
            "predicted_size": str(next1_raw.get("predicted_size") or "Big"),
            "predicted_color": str(next1_raw.get("predicted_color") or "Green"),
            "top3_digits": top3,
            "conviction_tier": public_tier,
        }

    sc = scorecard_summary if isinstance(scorecard_summary, dict) else {}
    chips_out: list[dict[str, Any]] = []
    for ch in list(sc.get("recent_chips") or [])[-10:]:
        if not isinstance(ch, dict):
            continue
        chips_out.append(
            {
                "period": str(ch.get("period") or ""),
                "predicted_size": str(ch.get("predicted_size") or ch.get("pred") or ""),
                "hit": bool(ch.get("hit", False)),
            }
        )

    scorecard_out = {
        "total_audited": int(sc.get("total_audited") or 0),
        "size_accuracy_pct": round(float(sc.get("size_accuracy_pct") or 50.0), 2),
        "color_accuracy_pct": round(float(sc.get("color_accuracy_pct") or 40.0), 2),
        "top3_accuracy_pct": round(float(sc.get("top3_accuracy_pct") or 30.0), 2),
        "recent_chips": chips_out,
    }

    return {
        "schema_version": 1,
        "generated_at_ist": str(
            snap.get("generated_at_ist") or format_ist_timestamp(datetime.now(timezone.utc))
        ),
        "timezone": IST_DISPLAY_LABEL,
        "clock": clock_out,
        "recent_draws": sanitized_draws,
        "next_1_summary": next1_out,
        "scorecard": scorecard_out,
    }


def sign_edge_payload(
    body_bytes: bytes,
    secret: str,
    *,
    timestamp: Optional[int] = None,
) -> tuple[str, str]:
    """Compute replay-safe HMAC-SHA256 signature header `t=<epoch>,v1=<hex>`."""
    if not secret:
        raise ValueError("HMAC secret must be non-empty")
    ts_str = str(int(time.time() if timestamp is None else timestamp))
    signed_msg = ts_str.encode("ascii") + b"." + body_bytes
    digest = hmac.new(secret.encode("utf-8"), signed_msg, hashlib.sha256).hexdigest()
    return ts_str, f"t={ts_str},v1={digest}"


def verify_edge_signature(
    body_bytes: bytes,
    secret: str,
    signature_header: str,
    *,
    max_skew_s: float = 60.0,
    now_ts: Optional[float] = None,
) -> bool:
    """Verify `t=<epoch>,v1=<hex>` signature inside replay window."""
    if not secret or not signature_header:
        return False
    parts: dict[str, str] = {}
    for item in signature_header.split(","):
        if "=" in item:
            k, v = item.split("=", 1)
            parts[k.strip()] = v.strip()
    ts_raw = parts.get("t", "")
    v1_raw = parts.get("v1", "")
    if not ts_raw or not v1_raw:
        return False
    try:
        ts_val = int(ts_raw)
    except ValueError:
        return False
    cur_ts = time.time() if now_ts is None else float(now_ts)
    if abs(cur_ts - ts_val) > max_skew_s:
        return False
    signed_msg = ts_raw.encode("ascii") + b"." + body_bytes
    expected = hmac.new(secret.encode("utf-8"), signed_msg, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, v1_raw.lower())


def load_project_env_file(env_path: Optional[Path] = None) -> int:
    """Load key=value pairs from `.env` without overriding explicit process environment variables."""
    target = Path(env_path) if env_path is not None else (Path(__file__).resolve().parent.parent / ".env")
    if not target.exists():
        return 0
    loaded = 0
    try:
        for raw_line in target.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            clean_key = key.strip()
            clean_val = val.strip().strip('"').strip("'")
            if clean_key and clean_key not in os.environ:
                os.environ[clean_key] = clean_val
                loaded += 1
    except Exception as exc:
        logger.debug("Optional .env load skipped (%s)", exc)
    return loaded


class EdgeSnapshotPublisher:
    """Non-blocking background publisher pushing sanitized projections to Cloudflare Edge KV."""

    def __init__(
        self,
        publish_url: Optional[str] = None,
        hmac_secret: Optional[str] = None,
    ) -> None:
        self._publish_url = (
            publish_url if publish_url is not None else os.environ.get("WINGO_EDGE_PUBLISH_URL", "")
        ).strip()
        self._hmac_secret = (
            hmac_secret if hmac_secret is not None else os.environ.get("WINGO_EDGE_HMAC_SECRET", "")
        ).strip()
        self._lock = threading.Lock()
        self._last_key: str = ""
        self._last_publish_mono: float = 0.0
        self._last_payload_hash: str = ""
        self._consecutive_failures: int = 0
        self._circuit_open_until_mono: float = 0.0
        self._min_interval_s: float = max(
            0.0,
            float(os.environ.get("WINGO_EDGE_MIN_PUBLISH_INTERVAL_S", "90.0")),
        )

    def is_configured(self) -> bool:
        return bool(self._publish_url and self._hmac_secret)

    def publish_sync(
        self,
        snapshot: Optional[dict[str, Any]],
        *,
        recent_draws: Optional[list[dict[str, Any]]] = None,
        clock_sync: Optional[dict[str, Any]] = None,
        scorecard_summary: Optional[dict[str, Any]] = None,
        force: bool = False,
    ) -> bool:
        import hashlib
        import time

        if not self.is_configured():
            return False
        now_mono = time.monotonic()
        with self._lock:
            if not force and now_mono < self._circuit_open_until_mono:
                return False
        sc_sum = scorecard_summary
        if sc_sum is None:
            try:
                sc_sum = PredictionScorecardLedger.get_instance().get_summary()
            except Exception:
                sc_sum = {}
        sanitized = build_sanitized_public_snapshot(
            snapshot,
            recent_draws=recent_draws,
            scorecard_summary=sc_sum,
            clock_sync=clock_sync,
        )
        # Hash content excluding volatile server clock to avoid wasting KV free-tier writes (1,000/day cap)
        stable_view = {k: v for k, v in sanitized.items() if k not in {"clock", "generated_at_ist"}}
        payload_hash = hashlib.sha256(
            json.dumps(stable_view, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        ).hexdigest()
        dedup_key = f"{sanitized.get('generated_at_ist')}|{(sanitized.get('next_1_summary') or {}).get('target_period')}"
        with self._lock:
            if not force and (dedup_key == self._last_key or payload_hash == self._last_payload_hash):
                return True
            if (
                not force
                and self._last_publish_mono > 0.0
                and (now_mono - self._last_publish_mono) < self._min_interval_s
            ):
                return True
        body = json.dumps(sanitized, separators=(",", ":"), default=str).encode("utf-8")
        ts_str, sig_hdr = sign_edge_payload(body, self._hmac_secret)
        last_ok = False
        for attempt in range(2):
            try:
                resp = httpx.post(
                    self._publish_url,
                    content=body,
                    headers={
                        "Content-Type": "application/json",
                        "X-WinGo-Timestamp": ts_str,
                        "X-WinGo-Signature": sig_hdr,
                    },
                    timeout=4.0,
                    trust_env=False,
                )
                if 200 <= resp.status_code < 300:
                    with self._lock:
                        self._last_key = dedup_key
                        self._last_payload_hash = payload_hash
                        self._last_publish_mono = time.monotonic()
                        self._consecutive_failures = 0
                        self._circuit_open_until_mono = 0.0
                    return True
                if resp.status_code < 500 and resp.status_code != 429:
                    logger.debug("Edge publish non-retryable status: %s", resp.status_code)
                    break
            except Exception as exc:
                logger.debug("Edge publish attempt %d failed (%s)", attempt + 1, exc)
            if attempt == 0:
                time.sleep(0.4)
        with self._lock:
            self._consecutive_failures += 1
            if self._consecutive_failures >= 3:
                backoff_s = min(300.0, 30.0 * (2 ** min(3, self._consecutive_failures - 3)))
                self._circuit_open_until_mono = time.monotonic() + backoff_s
        return last_ok

    def publish_async(
        self,
        snapshot: Optional[dict[str, Any]],
        *,
        recent_draws: Optional[list[dict[str, Any]]] = None,
        clock_sync: Optional[dict[str, Any]] = None,
        scorecard_summary: Optional[dict[str, Any]] = None,
    ) -> None:
        if not self.is_configured():
            return
        if os.environ.get("PYTEST_CURRENT_TEST"):
            return
        t = threading.Thread(
            target=self.publish_sync,
            kwargs={
                "snapshot": snapshot,
                "recent_draws": recent_draws,
                "clock_sync": clock_sync,
                "scorecard_summary": scorecard_summary,
            },
            name="WinGoEdgePublisher",
            daemon=True,
        )
        t.start()
