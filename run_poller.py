"""Standalone Background Poller Worker for WinGo Analytics.

Continuously polls YaarWin (or configured HTTP/simulation sources), drains the
persistent bounded queue, tracks multi-source failover health, maintains UTC time
synchronization, and survives Streamlit dashboard restarts.

Usage:
    python run_poller.py
    python run_poller.py --mode simulation --interval 2 --once
    python run_poller.py --mode yaarwin --interval 30 --backfill-pages 5
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import signal
import threading
from typing import Any, Optional

from operations.process_control import (
    clear_stop_sentinel,
    is_stop_sentinel_active,
    register_active_fetcher,
    register_process,
    unregister_active_fetcher,
    unregister_process,
)
from services.edge_publisher import load_project_env_file
from services.fetcher import WinGoDataFetcher
from time_service.clock import format_ist_timestamp


def setup_logger(verbose: bool = False) -> logging.Logger:
    from core.logging_config import setup_production_logging

    log_dir = Path(__file__).resolve().parent / "logs"
    level = logging.DEBUG if verbose else logging.INFO
    return setup_production_logging(
        "wingo_poller",
        log_dir=log_dir,
        level=level,
        attach_console=True,
        enable_jsonl=True,
    )


class LivePredictionWorker:
    """Dedicated single-worker thread with drop-stale semantics for instant live forecasts & alerts."""

    def __init__(self, db_path: Optional[str] = None, logger: Optional[logging.Logger] = None) -> None:
        self.db_path = db_path
        self.log = logger or logging.getLogger("wingo_poller")
        self._pending_round: Optional[dict[str, Any]] = None
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name="WinGoLivePredictionQueueWorker",
            daemon=True,
        )
        self._thread.start()

    def submit_round(self, round_row: dict[str, Any]) -> None:
        with self._lock:
            self._pending_round = round_row
            self._event.set()

    def stop(self) -> None:
        self._stop.set()
        self._event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        import time
        from services.live_trainer import get_live_trainer
        trainer = get_live_trainer(db_path=self.db_path)
        # Pre-warm fast preview so first live draw is instantaneous
        try:
            trainer.fast_preview_snapshot()
        except Exception as e:
            self.log.debug("Trainer pre-warm notice: %s", e)

        while not self._stop.is_set():
            self._event.wait(timeout=1.0)
            if self._stop.is_set():
                break
            with self._lock:
                current_round = self._pending_round
                self._pending_round = None
                self._event.clear()

            if current_round is None:
                continue

            try:
                t0 = time.perf_counter()
                res = trainer.fast_predict_and_dispatch(round_row=current_round)
                dur = time.perf_counter() - t0
                st = res.get("status")
                self.log.info(
                    "Continuous live prediction & Telegram alert completed in %.2fs (status=%s, period=%s)",
                    dur,
                    st,
                    current_round.get("period"),
                )
            except Exception as exc:
                self.log.warning("Continuous live prediction error: %s", exc)


def main(argv: Optional[list[str]] = None) -> int:
    load_project_env_file()
    parser = argparse.ArgumentParser(description="WinGo Analytics standalone live ingestion poller")
    parser.add_argument("--mode", default="yaarwin", choices=["yaarwin", "http", "simulation"])
    parser.add_argument("--interval", type=float, default=30.0)
    parser.add_argument("--type-id", type=int, default=30, choices=[30, 1, 2, 3])
    parser.add_argument("--source-url", default=None)
    parser.add_argument("--ws-url", default=None)
    parser.add_argument("--db-path", default=None)
    parser.add_argument("--backfill-pages", type=int, default=0)
    parser.add_argument("--once", action="store_true", help="Execute a single fetch tick and exit")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args(argv)

    log = setup_logger(args.verbose)
    fetcher = WinGoDataFetcher(
        interval=args.interval,
        mode=args.mode,
        source_url=args.source_url,
        yaarwin_type_id=args.type_id,
        db_path=args.db_path,
        ws_url=args.ws_url,
    )
    fetcher.warm_buffer_from_db(limit=120)

    if args.backfill_pages > 0 and args.mode == "yaarwin":
        bf = fetcher.backfill_missing_gaps(max_pages=args.backfill_pages)
        log.info("Startup backfill summary: %s", json.dumps(bf))

    if args.once:
        res = fetcher.tick_once()
        log.info("Single tick result: %s", json.dumps(res, default=str))
        return 0 if res.get("success") else 1

    stop_ev = threading.Event()

    def _on_signal(signum: int, _frame: Any) -> None:
        log.info("Received signal %s; shutting down poller gracefully...", signum)
        stop_ev.set()

    for sig_name in ("SIGINT", "SIGTERM"):
        if hasattr(signal, sig_name):
            signal.signal(getattr(signal, sig_name), _on_signal)

    pred_worker = LivePredictionWorker(db_path=args.db_path, logger=log)
    try:
        from services.telegram_bot import get_telegram_bot_service
        tg_bot = get_telegram_bot_service()
        tg_bot.start()
    except Exception as _ex:
        log.warning("Telegram bot service startup notice: %s", _ex)
        tg_bot = None

    def _on_draw_settled(round_row: dict[str, Any]) -> None:
        """Trigger instant continuous Next-1 prediction & live Telegram broadcast on settled round."""
        pred_worker.submit_round(round_row)

    fetcher.add_listener(_on_draw_settled)
    clear_stop_sentinel()
    fetcher.start()
    register_active_fetcher(fetcher)
    register_process("poller", os.getpid(), metadata={"mode": args.mode, "interval": args.interval, "type_id": args.type_id})
    log.info("Poller active (mode=%s, interval=%.1fs). Press Ctrl+C to stop.", args.mode, args.interval)
    try:
        while not stop_ev.is_set():
            if is_stop_sentinel_active():
                log.info("Stop sentinel detected; exiting poller gracefully.")
                break
            status = fetcher.get_status()
            if not status["is_running"]:
                log.warning("Poller thread unexpectedly stopped; restarting.")
                fetcher.start()
            stop_ev.wait(timeout=2.0)
    finally:
        if tg_bot:
            try:
                tg_bot.stop()
            except Exception:
                pass
        pred_worker.stop()
        fetcher.stop()
        unregister_active_fetcher(fetcher)
        unregister_process("poller", pid=os.getpid())
        log.info("Poller shut down cleanly at %s.", format_ist_timestamp(datetime.now(timezone.utc)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
