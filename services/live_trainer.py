"""Continuous Simultaneous Live AI/ML/GPU Trainer Service.

Watches live DuckDB / Parquet draws while WinGo polling runs, automatically incorporates
new rounds on RTX CUDA + Multi-Parameter Markov, and publishes zero-lag atomic forecast
& GPU statistical analysis snapshots for both the UI and FastAPI endpoints.
"""

from __future__ import annotations

import atexit
from datetime import datetime, timezone
import logging
from pathlib import Path
import os
import threading
import time
from typing import Any, Optional
import weakref

import pandas as pd
import psutil

# Balanced thread and CPU budget limits to maximize GPU throughput while keeping UI fluid
_num_threads = str(max(2, min(4, os.cpu_count() or 4)))
os.environ.setdefault("OMP_NUM_THREADS", _num_threads)
os.environ.setdefault("MKL_NUM_THREADS", _num_threads)
try:
    import torch
    torch.set_num_threads(int(_num_threads))
    torch.set_num_interop_threads(2)
except Exception:
    pass

try:
    _proc = psutil.Process()
    if hasattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS"):
        _proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
except Exception:
    pass

from analytics.ml_tiers import clear_gpu_stop, is_gpu_stopped, normalize_ml_scale_tier  # noqa: E402
from compute.gpu_manager import get_gpu_compute_manager  # noqa: E402
from database.connection import get_db_path  # noqa: E402
from database.repository import load_records_decoupled  # noqa: E402
from ml.live_predictor import (  # noqa: E402
    LIVE_FORECAST_JSON,
    LivePredictionEngine,
    compute_gpu_live_report,
    load_live_forecast_snapshot,
    save_live_forecast_snapshot,
)
from operations.parameters import ParameterManager  # noqa: E402
from services.edge_publisher import EdgeSnapshotPublisher  # noqa: E402
from services.fetcher import get_fetcher  # noqa: E402
from time_service.clock import DEFAULT_DISPLAY_TZ, IST_DISPLAY_LABEL, format_ist_timestamp, now_ist  # noqa: E402

logger = logging.getLogger(__name__)


def select_live_channel_ids(channel_ids: list[str]) -> list[str]:
    """Filter out sim/offline/replay channels and drop legacy synthetic_rng when real live channels exist."""
    non_sim = [
        str(ch)
        for ch in channel_ids
        if ch and not any(tok in str(ch).lower() for tok in ("sim", "offline", "replay", "dummy", "fake"))
    ]
    non_synth = [ch for ch in non_sim if "synth" not in ch.lower()]
    return non_synth if non_synth else non_sim


def filter_live_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Restrict a DataFrame to live channels, dropping legacy synthetic_rng when real live records exist."""
    if df is None or df.empty or "channel_id" not in df.columns:
        return df
    ch_strs = df["channel_id"].astype(str)
    allowed = set(select_live_channel_ids(ch_strs.unique().tolist()))
    return df.loc[ch_strs.isin(allowed)].copy()


class ContinuousLiveTrainer:
    """Thread-safe background orchestrator for simultaneous live learning & Next-1/Next-5 inference."""

    def __init__(self, db_path: Optional[str | Path] = None) -> None:
        self.db_path = Path(db_path).resolve() if db_path is not None else get_db_path()
        default_data_dir = (Path(__file__).resolve().parent.parent / "data").resolve()
        try:
            is_project_db = self.db_path.is_relative_to(default_data_dir)
        except ValueError:
            is_project_db = False
        self.snapshot_path = (
            LIVE_FORECAST_JSON
            if is_project_db
            else self.db_path.parent / f"{self.db_path.stem}_forecast.json"
        )
        self._lock = threading.RLock()
        self._engine_lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._is_running = False
        self._is_training_now = False
        self._gpu_mode = "default"
        self._auto_learn = True
        self._prefer_gpu = True
        self._min_retrain_interval_s = 900.0
        self._last_train_mono: Optional[float] = None
        self._last_fail_mono: Optional[float] = None
        self._last_seen_period = ""
        self._last_seen_count = 0
        self._cycle_count = 0
        self._last_error: Optional[str] = None
        self._last_status_ist: str = format_ist_timestamp(datetime.now(timezone.utc))
        self._engine = LivePredictionEngine(gpu_mode="default", prefer_gpu=True)
        if getattr(self._engine, "last_trained_period", None):
            self._last_seen_period = str(self._engine.last_trained_period)
        self._fetcher = get_fetcher(mode="yaarwin", yaarwin_type_id=30, db_path=self.db_path)
        self._edge_publisher = EdgeSnapshotPublisher()
        with _TRAINER_LOCK:
            _ACTIVE_TRAINERS.add(self)

    def _read_markov_params_from_db(self) -> dict[str, Any]:
        try:
            pm = ParameterManager(self.db_path)
            gpu_mode = normalize_ml_scale_tier(str(pm.get("mlops", "gpu_mode")))
            auto_learn = bool(pm.get("mlops", "auto_train_live"))
            prefer_gpu = bool(pm.get("compute", "prefer_gpu"))
            with self._lock:
                self._gpu_mode = gpu_mode
                self._auto_learn = auto_learn
                self._prefer_gpu = prefer_gpu
            return {
                "max_order": int(pm.get("mlops", "markov_max_order")),
                "alpha": float(pm.get("mlops", "markov_alpha")),
                "decay_halflife": int(pm.get("mlops", "markov_decay_halflife")),
                "temperature": float(pm.get("mlops", "markov_temperature")),
            }
        except Exception:
            return {"max_order": 5, "alpha": 1.25, "decay_halflife": 600, "temperature": 1.0}

    def start(
        self,
        *,
        gpu_mode: Optional[str] = None,
        auto_learn: bool = True,
        prefer_gpu: bool = True,
        run_immediate: bool = True,
    ) -> dict[str, Any]:
        """Start continuous simultaneous GPU training & live forecast worker."""
        clear_gpu_stop()
        with self._lock:
            if gpu_mode is not None:
                self._gpu_mode = normalize_ml_scale_tier(gpu_mode)
            self._auto_learn = bool(auto_learn)
            self._prefer_gpu = bool(prefer_gpu)
            if self._is_running and self._thread is not None and self._thread.is_alive():
                return self.get_status()
            self._stop_event.clear()
            self._is_running = True
            self._last_error = None
            self._thread = threading.Thread(
                target=self._loop,
                args=(run_immediate,),
                name="WinGoContinuousLiveTrainer",
                daemon=True,
            )
            self._thread.start()
        return self.get_status()

    def stop(self) -> bool:
        """Stop continuous GPU training cleanly without creating a global .stop_all sentinel."""
        with self._lock:
            was_running = self._is_running
            self._is_running = False
            self._stop_event.set()
            t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=4.0)
        with self._lock:
            self._thread = None
            self._is_training_now = False
            self._last_status_ist = format_ist_timestamp(datetime.now(timezone.utc))
        return was_running

    def set_gpu_mode(self, gpu_mode: str) -> str:
        norm = normalize_ml_scale_tier(gpu_mode)
        with self._lock:
            self._gpu_mode = norm
        with self._engine_lock:
            self._engine.gpu_mode = norm
        return norm

    def _load_live_records(self, limit_rows: Optional[int] = None) -> pd.DataFrame:
        """Load decoupled live dataset (excluding sim/offline/replay, and legacy synthetic when live exists) safely."""
        df = load_records_decoupled("all", db_path=self.db_path, timeout=4.0)
        if df is None or df.empty:
            return pd.DataFrame()
        df = filter_live_dataframe(df)
        if df is None or df.empty:
            return pd.DataFrame()
        if "period" in df.columns:
            from core.temporal import sort_key_for_period

            df = df.assign(_sk=df["period"].map(sort_key_for_period)).sort_values("_sk", kind="mergesort").drop(columns=["_sk"])
        if limit_rows is not None and int(limit_rows) > 0 and len(df) > int(limit_rows):
            df = df.tail(int(limit_rows))
        return df.reset_index(drop=True)

    def train_and_forecast_async(
        self,
        *,
        gpu_mode: Optional[str] = None,
        prefer_gpu: Optional[bool] = None,
        force_retrain: bool = True,
        limit_rows: Optional[int] = None,
    ) -> bool:
        """Trigger an asynchronous background training and forecasting cycle."""
        with self._lock:
            if self._is_training_now:
                return False

        def _bg_worker() -> None:
            try:
                self.train_and_forecast_once(
                    gpu_mode=gpu_mode,
                    prefer_gpu=prefer_gpu,
                    force_retrain=force_retrain,
                    limit_rows=limit_rows,
                )
            except Exception as exc:
                logger.warning("Async background training failed: %s", exc)

        t = threading.Thread(
            target=_bg_worker,
            name="WinGoAsyncTrainerWorker",
            daemon=True,
        )
        t.start()
        return True

    def train_and_forecast_once(
        self,
        *,
        gpu_mode: Optional[str] = None,
        prefer_gpu: Optional[bool] = None,
        force_retrain: bool = True,
        limit_rows: Optional[int] = None,
    ) -> dict[str, Any]:
        """Execute one synchronous GPU training + statistical report + Next-1/Next-5 forecast cycle."""
        if is_gpu_stopped():
            return {"status": "stopped", "message": "Global stop sentinel is active; refusing to start training."}
        mcfg = self._read_markov_params_from_db()
        with self._lock:
            mode = normalize_ml_scale_tier(gpu_mode or self._gpu_mode)
            use_gpu = self._prefer_gpu if prefer_gpu is None else bool(prefer_gpu)
            self._gpu_mode = mode
            self._engine.gpu_mode = mode
            self._engine.prefer_gpu = use_gpu
            self._is_training_now = True

        try:
            with self._engine_lock:
                df = self._load_live_records(limit_rows=limit_rows)

                if df is None or df.empty:
                    gpu_report = compute_gpu_live_report(df, prefer_gpu=use_gpu)
                    payload = {
                        "status": "empty",
                        "timezone": IST_DISPLAY_LABEL,
                        "generated_at_ist": format_ist_timestamp(datetime.now(timezone.utc)),
                        "gpu_live_report": gpu_report,
                        "forecast": {"status": "empty", "predictions": []},
                        "trainer_status": self.get_status(),
                    }
                    save_live_forecast_snapshot(payload, path=self.snapshot_path)
                    return payload

                from core.temporal import sort_key_for_period

                n_rows = int(len(df))
                latest_period = str(df["period"].iloc[-1]) if "period" in df.columns else ""
                need_full = force_retrain or self._engine.markov_model is None or not self._engine.binary_models

                if need_full:
                    if force_retrain:
                        self._engine.fit_all(df, gpu_mode=mode, markov_config=mcfg)
                    else:
                        self._engine.fit_fast_preview(df.tail(300), markov_config=mcfg)

                    # Re-read newest draws that arrived during GPU training and update Markov priors incrementally.
                    df_fresh = self._load_live_records(limit_rows=limit_rows)
                    if df_fresh is not None and not df_fresh.empty:
                        fresh_latest = str(df_fresh["period"].iloc[-1]) if "period" in df_fresh.columns else ""
                        if fresh_latest and latest_period and sort_key_for_period(fresh_latest) > sort_key_for_period(latest_period) and "number" in df_fresh.columns:
                            lp_key = sort_key_for_period(latest_period)
                            mask_new = df_fresh["period"].map(lambda p: sort_key_for_period(p) > lp_key)
                            new_nums = df_fresh.loc[mask_new, "number"].dropna().astype(int).tolist()
                            if new_nums and self._engine.markov_model is not None:
                                self._engine.markov_model.partial_update(new_nums)
                        df = df_fresh
                        n_rows = int(len(df))
                        latest_period = fresh_latest
                elif sort_key_for_period(latest_period) > sort_key_for_period(self._last_seen_period) and "number" in df.columns:
                    last_key = sort_key_for_period(self._last_seen_period) if self._last_seen_period else (-1,)
                    mask_new = df["period"].map(lambda p: sort_key_for_period(p) > last_key) if self._last_seen_period else pd.Series(True, index=df.index)
                    new_nums = df.loc[mask_new, "number"].dropna().astype(int).tolist()
                    if new_nums and self._engine.markov_model is not None:
                        self._engine.markov_model.partial_update(new_nums)

                clock_snap = self._fetcher.get_live_clock_sync(timeout=0.8, force=False)
                gpu_report = compute_gpu_live_report(df.tail(150), prefer_gpu=use_gpu)
                forecast = self._engine.predict_next_5(df.tail(250), clock_snap=clock_snap)

                with self._lock:
                    self._cycle_count += 1
                    self._last_train_mono = time.monotonic()
                    self._last_fail_mono = None
                    self._last_seen_count = n_rows
                    self._last_seen_period = latest_period
                    self._last_error = None
                    self._last_status_ist = format_ist_timestamp(datetime.now(timezone.utc))

                payload = {
                    "status": forecast.get("status", "ready"),
                    "timezone": IST_DISPLAY_LABEL,
                    "generated_at_ist": format_ist_timestamp(datetime.now(timezone.utc)),
                    "clock": clock_snap,
                    "gpu_live_report": gpu_report,
                    "forecast": forecast,
                    "trainer_status": self.get_status(),
                }
                save_live_forecast_snapshot(payload, path=self.snapshot_path)
                self._edge_publisher.publish_async(
                    payload,
                    recent_draws=self._fetcher.get_live_recent_rounds(30),
                    clock_sync=clock_snap,
                )
                return payload
        except Exception as exc:
            err_msg = str(exc)[:300]
            logger.warning("ContinuousLiveTrainer cycle error: %s", err_msg)
            with self._lock:
                self._last_fail_mono = time.monotonic()
                self._last_error = err_msg
                self._last_status_ist = format_ist_timestamp(datetime.now(timezone.utc))
            return {"status": "error", "error": err_msg, "trainer_status": self.get_status()}
        finally:
            with self._lock:
                self._is_training_now = False

    def fast_predict_and_dispatch(
        self,
        *,
        round_row: Optional[dict[str, Any]] = None,
        limit_rows: int = 300,
    ) -> dict[str, Any]:
        """Sub-second (<300ms) online inference & Telegram dispatch triggered immediately on draw settlement."""
        t0 = time.perf_counter()
        mcfg = self._read_markov_params_from_db()
        with self._lock:
            use_gpu = self._prefer_gpu

        with self._engine_lock:
            df = self._load_live_records(limit_rows=limit_rows)
            if df is None or df.empty:
                return {"status": "empty", "message": "No live records"}

            from core.temporal import sort_key_for_period

            if round_row and isinstance(round_row, dict) and round_row.get("period") and "period" in df.columns:
                rr_period = str(round_row.get("period", "")).strip()
                if rr_period and rr_period not in set(df["period"].astype(str)):
                    df = pd.concat([df, pd.DataFrame([round_row])], ignore_index=True)

            latest_period = str(df["period"].iloc[-1]) if "period" in df.columns else ""
            with self._lock:
                prev_seen_period = self._last_seen_period

            # Warm up fast preview models if uninitialized
            if self._engine.markov_model is None or not self._engine.binary_models:
                self._engine.fit_fast_preview(df.tail(300), markov_config=mcfg)
            else:
                if sort_key_for_period(latest_period) > sort_key_for_period(prev_seen_period) and "number" in df.columns:
                    last_key = sort_key_for_period(prev_seen_period) if prev_seen_period else None
                    mask_new = df["period"].map(lambda p: sort_key_for_period(p) > last_key) if last_key is not None else pd.Series(True, index=df.index)
                    new_nums = df.loc[mask_new, "number"].dropna().astype(int).tolist()
                    if new_nums:
                        try:
                            self._engine.markov_model.partial_update(new_nums)
                        except Exception as ex:
                            logger.debug("Markov partial update notice: %s", ex)
                    if self._engine.tensor_markov_5d is not None:
                        try:
                            self._engine.tensor_markov_5d.fit_sequence(df["number"].tail(50).astype(int).to_numpy())
                        except Exception as ex:
                            logger.debug("TensorMarkov5D partial update notice: %s", ex)

            clock_snap = self._fetcher.get_live_clock_sync(timeout=0.6, force=False)
            gpu_report = compute_gpu_live_report(df.tail(100), prefer_gpu=use_gpu)
            forecast = self._engine.predict_next_5(df.tail(250), clock_snap=clock_snap)

            with self._lock:
                self._cycle_count += 1
                if self._last_train_mono is None:
                    self._last_train_mono = time.monotonic()
                self._last_seen_count = len(df)
                self._last_seen_period = latest_period
                self._last_error = None
                self._last_status_ist = format_ist_timestamp(datetime.now(timezone.utc))

            payload = {
                "status": forecast.get("status", "ready"),
                "timezone": IST_DISPLAY_LABEL,
                "generated_at_ist": format_ist_timestamp(datetime.now(timezone.utc)),
                "clock": clock_snap,
                "gpu_live_report": gpu_report,
                "forecast": forecast,
                "trainer_status": self.get_status(),
            }
            save_live_forecast_snapshot(payload, path=self.snapshot_path)
        self._edge_publisher.publish_async(
            payload,
            recent_draws=self._fetcher.get_live_recent_rounds(30),
            clock_sync=clock_snap,
        )
        dur = round(time.perf_counter() - t0, 3)
        logger.info(
            "fast_predict_and_dispatch completed in %.3fs for period %s (status=%s)",
            dur,
            latest_period,
            payload.get("status"),
        )
        return payload

    def fast_preview_snapshot(
        self,
        df: Optional[pd.DataFrame] = None,
        *,
        gpu_mode: Optional[str] = None,
        prefer_gpu: Optional[bool] = None,
    ) -> dict[str, Any]:
        """Fast non-blocking preview snapshot (Markov + CUDA statistical report) when no checkpoint exists yet."""
        mcfg = self._read_markov_params_from_db()
        mode = normalize_ml_scale_tier(gpu_mode or self._gpu_mode)
        use_gpu = self._prefer_gpu if prefer_gpu is None else bool(prefer_gpu)
        data = filter_live_dataframe(df) if df is not None and not df.empty else self._load_live_records(limit_rows=300)
        clock_snap = self._fetcher.get_live_clock_sync(timeout=0.6, force=False)
        gpu_report = compute_gpu_live_report(data.tail(100) if data is not None else pd.DataFrame(), prefer_gpu=use_gpu)
        if data is None or len(data) < 30:
            payload = {
                "status": "empty",
                "timezone": IST_DISPLAY_LABEL,
                "generated_at_ist": format_ist_timestamp(datetime.now(timezone.utc)),
                "clock": clock_snap,
                "gpu_live_report": gpu_report,
                "forecast": {"status": "empty", "predictions": []},
                "trainer_status": self.get_status(),
            }
            save_live_forecast_snapshot(payload, path=self.snapshot_path)
            return payload

        with self._engine_lock:
            with self._lock:
                if self._is_training_now:
                    existing = self.get_latest_snapshot()
                    if existing is not None:
                        return existing
                self._engine.gpu_mode = mode
                self._engine.prefer_gpu = use_gpu
                self._engine.fit_fast_preview(data.tail(300), markov_config=mcfg)
                forecast = self._engine.predict_next_5(data.tail(250), clock_snap=clock_snap)
                with self._lock:
                    self._last_seen_period = str(data["period"].iloc[-1]) if "period" in data.columns else ""
                    self._last_seen_count = int(len(data))

            payload = {
                "status": forecast.get("status", "ready"),
                "timezone": IST_DISPLAY_LABEL,
                "generated_at_ist": format_ist_timestamp(datetime.now(timezone.utc)),
                "clock": clock_snap,
                "gpu_live_report": gpu_report,
                "forecast": forecast,
                "trainer_status": self.get_status(),
            }
            save_live_forecast_snapshot(payload, path=self.snapshot_path)
        return payload

    def _loop(self, run_immediate: bool) -> None:
        gpu_mgr = get_gpu_compute_manager()
        first = run_immediate
        while not self._stop_event.is_set() and not is_gpu_stopped():
            try:
                self._read_markov_params_from_db()
                # Ultra-fast microsecond check from fetcher ring buffer first
                cur_period = ""
                recent_recs = self._fetcher.get_live_recent_rounds(1)
                if recent_recs:
                    cur_period = str(recent_recs[-1].get("period", ""))
                if not cur_period:
                    df_check = self._load_live_records(limit_rows=15)
                    if df_check is not None and not df_check.empty and "period" in df_check.columns:
                        cur_period = str(df_check["period"].iloc[-1])

                now_m = time.monotonic()
                with self._lock:
                    last_seen_p = self._last_seen_period
                    last_train_m = self._last_train_mono
                    last_fail_m = self._last_fail_mono
                    min_retrain_s = self._min_retrain_interval_s
                    auto_learn_flag = self._auto_learn
                    active_gpu_mode = self._gpu_mode
                    active_prefer_gpu = self._prefer_gpu
                period_changed = bool(cur_period and cur_period != last_seen_p)
                cooldown_elapsed = (
                    last_train_m is None or (now_m - last_train_m) >= min_retrain_s
                ) and (last_fail_m is None or (now_m - last_fail_m) >= 60.0)

                if first:
                    first = False
                    self.fast_predict_and_dispatch()
                elif period_changed:
                    # Ultra-fast zero-lag online forecast & Telegram alert upon draw settlement
                    self.fast_predict_and_dispatch()
                elif auto_learn_flag and cooldown_elapsed:
                    # Scheduled background deep neural retraining (every 15 min)
                    def _job(
                        job_rec: Any,
                        checkpoint_guard: Any,
                        gm: str = active_gpu_mode,
                        pg: bool = active_prefer_gpu,
                    ) -> dict[str, Any]:
                        checkpoint_guard()
                        return self.train_and_forecast_once(
                            gpu_mode=gm,
                            prefer_gpu=pg,
                            force_retrain=True,
                        )

                    rec = gpu_mgr.submit_job(
                        f"Live AI/GPU Train ({active_gpu_mode})",
                        _job,
                        job_type="training",
                        prefer_gpu=active_prefer_gpu,
                    )
                    while not self._stop_event.is_set() and not is_gpu_stopped():
                        st_job = gpu_mgr.get_job(rec.job_id) or {}
                        if st_job.get("state") in {"COMPLETED", "FAILED", "CANCELLED"}:
                            break
                        self._stop_event.wait(timeout=0.5)
                    if self._stop_event.is_set() or is_gpu_stopped():
                        gpu_mgr.cancel_job(rec.job_id)
            except Exception as exc:
                logger.debug("Live trainer watcher tick notice: %s", exc)
            self._stop_event.wait(timeout=2.0)

        with self._lock:
            self._is_running = False
            self._is_training_now = False

    def is_snapshot_stale(
        self,
        snapshot: Optional[dict[str, Any]],
        latest_period: Optional[str] = None,
        max_age_seconds: float = 65.0,
    ) -> bool:
        """Determine whether a live forecast snapshot is stale or expired.

        A snapshot is considered stale if:
          1. It is None, empty, or missing Next-1 prediction data.
          2. The predicted Next-1 period has already concluded (next_1.period <= latest_period).
          3. The snapshot's latest_settled_period is behind the newest settled period.
          4. The snapshot was generated more than max_age_seconds ago in IST.
        """
        if not snapshot or not isinstance(snapshot, dict):
            return True
        fc = snapshot.get("forecast") or {}
        if not fc or not isinstance(fc, dict):
            return True
        next_1 = fc.get("next_1") or {}
        if not next_1 or not isinstance(next_1, dict) or not next_1.get("period"):
            return True

        next1_p = str(next_1.get("period") or "").strip()
        settled_snap = str(fc.get("latest_settled_period") or "").strip()

        if latest_period:
            lat_p = str(latest_period).strip()
            if lat_p:
                from core.temporal import sort_key_for_period

                lat_key = sort_key_for_period(lat_p)
                if next1_p and sort_key_for_period(next1_p) <= lat_key:
                    return True
                if settled_snap and sort_key_for_period(settled_snap) < lat_key:
                    return True

        gen_str = snapshot.get("generated_at_ist") or ""
        if gen_str:
            try:
                clean = gen_str.replace(" IST", "").strip()
                dt = datetime.strptime(clean, "%Y-%m-%d %H:%M:%S").replace(tzinfo=DEFAULT_DISPLAY_TZ)
                age = (now_ist() - dt).total_seconds()
                if age > max_age_seconds:
                    return True
            except Exception:
                pass
        return False

    def get_latest_snapshot(self) -> Optional[dict[str, Any]]:
        """Read latest zero-lag atomic forecast & GPU report (from disk or current memory)."""
        return load_live_forecast_snapshot(self.snapshot_path)

    def get_or_refresh_snapshot(
        self,
        df: Optional[pd.DataFrame] = None,
        *,
        latest_period: Optional[str] = None,
        max_age_seconds: float = 65.0,
        gpu_mode: Optional[str] = None,
        prefer_gpu: Optional[bool] = None,
    ) -> dict[str, Any]:
        """Fetch latest forecast snapshot; if missing or stale, coalesce refresh to a single worker."""
        snap = self.get_latest_snapshot()
        if not self.is_snapshot_stale(snap, latest_period=latest_period, max_age_seconds=max_age_seconds):
            return snap  # type: ignore[return-value]
        with self._engine_lock:
            snap_after = self.get_latest_snapshot()
            if not self.is_snapshot_stale(snap_after, latest_period=latest_period, max_age_seconds=max_age_seconds):
                return snap_after  # type: ignore[return-value]
            return self.fast_preview_snapshot(df, gpu_mode=gpu_mode, prefer_gpu=prefer_gpu)

    def ensure_running(
        self,
        *,
        gpu_mode: Optional[str] = None,
        auto_learn: bool = True,
        prefer_gpu: bool = True,
    ) -> bool:
        """Ensure continuous background learning thread is running if auto_learn is active."""
        with self._lock:
            if self._is_running and self._thread is not None and self._thread.is_alive():
                return True
        if auto_learn:
            self.start(gpu_mode=gpu_mode, auto_learn=True, prefer_gpu=prefer_gpu, run_immediate=False)
            return True
        return False

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "is_running": self._is_running and self._thread is not None and self._thread.is_alive(),
                "is_training_now": self._is_training_now,
                "auto_learn": self._auto_learn,
                "gpu_mode": self._gpu_mode,
                "prefer_gpu": self._prefer_gpu,
                "cycle_count": self._cycle_count,
                "total_parameters": self._engine.total_parameters,
                "devices": self._engine.gpu_device_summary,
                "last_seen_period": self._last_seen_period,
                "last_trained_rows": self._engine.last_trained_rows,
                "last_trained_ist": self._engine.last_trained_ist,
                "last_train_duration_ms": self._engine.last_train_duration_ms,
                "last_status_ist": self._last_status_ist,
                "last_error": self._last_error,
                "timezone": IST_DISPLAY_LABEL,
            }


_TRAINER_SINGLETONS: dict[str, ContinuousLiveTrainer] = {}
_ACTIVE_TRAINERS: "weakref.WeakSet[ContinuousLiveTrainer]" = weakref.WeakSet()
_TRAINER_LOCK = threading.RLock()


def get_live_trainer(db_path: Optional[str | Path] = None) -> ContinuousLiveTrainer:
    resolved = (Path(db_path) if db_path is not None else get_db_path()).resolve()
    key = str(resolved)
    with _TRAINER_LOCK:
        inst = _TRAINER_SINGLETONS.get(key)
        if inst is None:
            if len(_TRAINER_SINGLETONS) >= 16:
                for old_k in list(_TRAINER_SINGLETONS.keys()):
                    old_inst = _TRAINER_SINGLETONS[old_k]
                    if not old_inst.get_status().get("is_running"):
                        _TRAINER_SINGLETONS.pop(old_k, None)
                        if len(_TRAINER_SINGLETONS) < 16:
                            break
            inst = ContinuousLiveTrainer(db_path=resolved)
            _TRAINER_SINGLETONS[key] = inst
        return inst


def _stop_all_trainers_atexit() -> None:
    with _TRAINER_LOCK:
        trainers = list({*_TRAINER_SINGLETONS.values(), *_ACTIVE_TRAINERS})
    for tr in trainers:
        try:
            tr.stop()
        except Exception:
            pass


atexit.register(_stop_all_trainers_atexit)
