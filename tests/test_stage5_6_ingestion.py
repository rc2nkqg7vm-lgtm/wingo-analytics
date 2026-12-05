"""Stage 5 & 6 tests: Time Service, Persistent Bounded Queue, Failover, TLS Fetcher, WS Fallback, System Monitor."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import time
from unittest.mock import MagicMock, patch

import pandas as pd

from ingestion.queue import PersistentBoundedQueue
from ingestion.sources import MultiSourceIngestionManager, SourceDescriptor
from ingestion.ws_client import WinGoWebSocketClient
from services.fetcher import WinGoDataFetcher
from services.system_monitor import (
    get_system_snapshot,
    record_error_event,
    record_inference_event,
    render_prometheus_metrics,
    reset_system_monitor,
)
from time_service.clock import (
    TimeService,
    build_timestamp_envelope,
    filter_frame_by_time_window,
    normalize_provider_timestamp_utc,
)


class TestTimeService:
    def test_ist_to_utc_normalization_and_envelope(self) -> None:
        utc_dt = normalize_provider_timestamp_utc("2026-11-12 07:37:58")
        assert utc_dt is not None
        assert utc_dt.tzinfo == timezone.utc
        assert utc_dt.hour == 2 and utc_dt.minute == 7 and utc_dt.second == 58

        env = build_timestamp_envelope(
            provider_event_time="2026-11-12 07:37:58",
            server_response_time="2026-11-12 07:38:00",
        )
        assert env.provider_event_time_utc.startswith("2026-11-12T02:07:58")
        assert env.server_response_time_utc is not None
        assert env.receipt_time_utc
        assert env.ingestion_time_utc

    def test_clock_offset_uncertainty_and_window_filtering(self) -> None:
        ts = TimeService()
        t0 = datetime(2026, 11, 12, 2, 0, 0, tzinfo=timezone.utc)
        t1 = t0 + timedelta(milliseconds=80)
        snap = ts.record_server_sample(
            source_id="yaarwin",
            server_time="2026-11-12T02:00:00.540000+00:00",
            request_sent_utc=t0,
            response_received_utc=t1,
        )
        assert snap.synchronized is True
        assert abs(snap.offset_ms - 500.0) < 5.0
        assert snap.uncertainty_ms > 0.0

        now = datetime(2026, 11, 12, 12, 0, 0, tzinfo=timezone.utc)
        df = pd.DataFrame(
            {
                "period": ["p1", "p2", "p3"],
                "timestamp": [
                    (now - timedelta(hours=36)).isoformat(),
                    (now - timedelta(hours=5)).isoformat(),
                    (now - timedelta(minutes=20)).isoformat(),
                ],
                "number": [1, 5, 9],
            }
        )
        w1h, meta1h = filter_frame_by_time_window(df, "1h", reference_now=now)
        assert len(w1h) == 1 and meta1h["verified_available"] is True

        w_empty, meta_empty = filter_frame_by_time_window(
            df,
            "custom",
            custom_start=now - timedelta(days=10),
            custom_end=now - timedelta(days=5),
        )
        assert w_empty.empty and meta_empty["verified_available"] is False


class TestPersistentBoundedQueue:
    def test_backpressure_policies_and_crash_recovery(self, tmp_path: Path) -> None:
        qdb = tmp_path / "queue.sqlite"
        q = PersistentBoundedQueue(qdb, max_items=3, max_age_seconds=3600.0, overflow_policy="drop_oldest")
        for i in range(5):
            res = q.enqueue({"seq": i}, source_id="yaarwin", channel_id="wingo_30s")
            assert res.accepted is True
        assert q.get_metrics()["depth"] == 3
        assert q.get_metrics()["evicted_oldest_total"] == 2

        # Dequeue without ack -> simulate process crash & new instance after lease expiry
        claimed = q.dequeue_batch(limit=2, lease_seconds=1.0)
        assert [c.payload["seq"] for c in claimed] == [2, 3]
        time.sleep(1.1)

        q_restarted = PersistentBoundedQueue(qdb, max_items=3, max_age_seconds=3600.0, overflow_policy="reject_new")
        recovered = q_restarted.dequeue_batch(limit=3, lease_seconds=5.0)
        assert [c.payload["seq"] for c in recovered] == [2, 3, 4]
        assert q_restarted.enqueue({"seq": 99}).accepted is False

        # Test nack -> dead letter after max_retries
        status = q_restarted.nack(recovered[0].queue_id, error="poison", max_retries=1)
        assert status == "dead_lettered"
        assert len(q_restarted.list_dead_letters()) == 1

        q_restarted.ack([recovered[1].queue_id, recovered[2].queue_id])
        assert q_restarted.get_metrics()["depth"] == 0


class TestMultiSourceFailoverAndFetcher:
    def test_failover_and_failback(self) -> None:
        p = SourceDescriptor("src_a", "Primary", "yaarwin", priority=1, channel_id="wingo_30s", role="primary")
        s = SourceDescriptor("src_b", "Secondary", "http", priority=2, channel_id="wingo_30s", endpoint_url="https://example.org", role="secondary")
        mgr = MultiSourceIngestionManager([p, s], failure_threshold=2, circuit_cooldown_s=5.0)
        assert mgr.get_active_source().source_id == "src_a"
        mgr.record_failure("src_a", error="timeout 1")
        assert mgr.get_active_source().source_id == "src_a"
        nxt = mgr.record_failure("src_a", error="timeout 2")
        assert nxt is not None and nxt.source_id == "src_b"
        assert len(mgr.get_status()["recent_failovers"]) >= 1

    def test_fetcher_strict_tls_mock_lock_queue_and_lifecycle(self, tmp_path: Path) -> None:
        dbp = tmp_path / "test_live.duckdb"
        fetcher = WinGoDataFetcher(interval=0.2, mode="simulation", db_path=dbp)

        # Pause/Resume lifecycle
        assert fetcher.start() is True
        deadline = time.time() + 2.0
        while time.time() < deadline and fetcher.get_status()["rounds_fetched_count"] < 1:
            time.sleep(0.05)
        assert fetcher.pause() is True
        assert fetcher.is_paused() is True
        assert fetcher.resume() is True
        assert fetcher.is_paused() is False
        assert fetcher.stop() is True

        # Strict YaarWin parsing + rollover + signature exclusion of timestamp/signature
        from services.fetcher import _sign_yaarwin_payload

        base_body = {"language": 0, "pageNo": 1, "pageSize": 10, "random": "0" * 32, "typeId": 30}
        sig_clean = _sign_yaarwin_payload(base_body)
        sig_with_ts = _sign_yaarwin_payload({**base_body, "timestamp": 1762916465, "signature": "OLD", "track": "x"})
        assert sig_with_ts == sig_clean

        assert fetcher._advance_issue_str("20261111100052880", 1) == "20261112100050001"
        payload = {
            "code": 0,
            "msg": "Succeed",
            "serviceNowTime": "2026-11-12 07:37:58",
            "data": {
                "list": [
                    {"issueNumber": "20261112100050001", "number": "8", "colour": "red"},
                    {"issueNumber": "20261111100052880", "number": "5", "colour": "green,violet"},
                ]
            },
        }
        captured_bodies: list[dict] = []
        mock_resp = MagicMock()
        mock_resp.read.return_value = json.dumps(payload).encode("utf-8")
        mock_resp.__enter__.return_value = mock_resp
        mock_resp.__exit__.return_value = None

        def _capture_urlopen(req, *args, **kwargs):
            captured_bodies.append(json.loads(req.data.decode("utf-8")))
            return mock_resp

        with patch("urllib.request.urlopen", side_effect=_capture_urlopen):
            df = fetcher._fetch_yaarwin_data(page_size=2, page_no=1, type_id=30)
        assert len(df) == 2
        assert set(df["period"]) == {"20261112100050001", "20261111100052880"}
        assert len(captured_bodies) == 1
        sent = captured_bodies[0]
        assert "timestamp" in sent and "signature" in sent
        assert sent["signature"] == _sign_yaarwin_payload({k: v for k, v in sent.items() if k not in {"timestamp", "signature"}})

        # DuckDB lock routes payload into persistent queue cleanly
        with patch.object(fetcher, "_persist_to_database", side_effect=OSError("database is locked")):
            tick = fetcher.tick_once()
        assert tick["success"] is True and tick["queued"] is True
        assert fetcher.queue.get_metrics()["depth"] >= 1
        drained = fetcher.drain_persistent_queue(max_items=10)
        assert drained["persisted"] >= 1

        # Buffer deduplicates repeated periods & merges rows persisted by external writer
        fetcher._upsert_buffer_rows([
            {"channel_id": "wingo_30s", "period": "20261112100050361", "number": 6, "big_small": "Big", "colors": "red"},
            {"channel_id": "wingo_30s", "period": "20261112100050361", "number": 6, "big_small": "Big", "colors": "red"},
        ])
        live_rows = fetcher.get_live_recent_rounds(20)
        periods_seen = [r["period"] for r in live_rows]
        assert len(periods_seen) == len(set(periods_seen))
        assert fetcher.get_recent_rounds(20) == [
            r for r in fetcher.get_recent_rounds(20) if r.get("period")
        ]
        assert periods_seen.count("20261112100050361") == 1

        # YaarWin live tick_once uses uncached pageSize=20 (not cached pageSize=10)
        yw_fetcher = WinGoDataFetcher(interval=30.0, mode="yaarwin", db_path=dbp)
        captured_bodies.clear()
        with patch("urllib.request.urlopen", side_effect=_capture_urlopen):
            yw_tick = yw_fetcher.tick_once()
        assert yw_tick["success"] is True
        assert captured_bodies and captured_bodies[0]["pageSize"] == 20

    def test_ws_unconfigured_falls_back_to_polling(self) -> None:
        ws = WinGoWebSocketClient(None)
        assert ws.start() is False
        assert ws.get_status()["state"] == "polling_fallback"

    def test_poller_cli_once_and_system_monitor(self, tmp_path: Path) -> None:
        from run_poller import main as poller_main

        reset_system_monitor()
        dbp = tmp_path / "cli_poll.duckdb"
        rc = poller_main(["--mode", "simulation", "--db-path", str(dbp), "--once"])
        assert rc == 0

        record_error_event("unit_test", "sample warning")
        record_inference_event(stage="bench", model_count=2, latency_ms=12.4, gpu_used=True, device="cuda:0")
        snap = get_system_snapshot()
        assert snap["error_count"] >= 1
        assert snap["inference_count"] >= 1
        prom = render_prometheus_metrics()
        assert "wingo_uptime_seconds" in prom
        assert "wingo_inference_runs_total" in prom
