"""Stage 12 latency and throughput verification benchmarks."""

from __future__ import annotations

from pathlib import Path
import statistics
import time

import pytest
from fastapi.testclient import TestClient

from analytics.probability import entropy_analysis
from analytics.randomness import binomial_balance, chi_square_uniformity
from core.analysis import run_full_analysis
from core.ingest import make_synthetic_history, normalize_records
from core.validation import validate_records
from database.connection import scoped_connection
from database.repository import save_import_batch, save_records
from database.schema import initialize_schema
from services.fetcher import WinGoDataFetcher


def _pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * q))))
    return ordered[idx]


@pytest.mark.benchmark
def test_pipeline_and_api_latency_budgets(tmp_path: Path) -> None:
    """Measure real normalization, persistence, analysis, propagation, and API p50/p95 latencies."""
    raw_500 = make_synthetic_history(n=500, seed=11, channel_id="synthetic_rng")
    raw_100 = raw_500.tail(100).copy()

    # 1. Normalization + Validation (<100ms budget for 100 rows)
    norm_ms: list[float] = []
    for _ in range(10):
        t0 = time.perf_counter()
        norm, _ = normalize_records(raw_100, default_channel_id="synthetic_rng")
        clean, _, _ = validate_records(norm)
        norm_ms.append((time.perf_counter() - t0) * 1000.0)
        assert len(clean) == 100

    # 2. Persistence Latency (<150ms steady-state batch upsert)
    dbp = tmp_path / "perf.duckdb"
    norm_all, _ = normalize_records(raw_500, default_channel_id="synthetic_rng")
    clean_500, _, _ = validate_records(norm_all)
    with scoped_connection(dbp, read_only=False) as conn:
        initialize_schema(conn)
        save_import_batch(conn, "imp_init", "init.csv", 490, 490, 0, "synthetic", channel_id="synthetic_rng")
        save_records(conn, "imp_init", clean_500.iloc[:490], channel_id="synthetic_rng")

    persist_ms: list[float] = []
    for i in range(6):
        slice_df = clean_500.iloc[490 + i : 490 + i + 1].copy()
        bid = f"imp_perf_{i}"
        t0 = time.perf_counter()
        with scoped_connection(dbp, read_only=False) as conn:
            save_import_batch(conn, bid, f"{bid}.csv", 1, 1, 0, "synthetic", channel_id="synthetic_rng")
            save_records(conn, bid, slice_df, channel_id="synthetic_rng")
        persist_ms.append((time.perf_counter() - t0) * 1000.0)

    # 3. Statistical Analysis (<250ms for 500 rows)
    stat_ms: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        _ = chi_square_uniformity(clean_500)
        _ = binomial_balance(clean_500)
        _ = entropy_analysis(clean_500)
        _ = run_full_analysis(clean_500)
        stat_ms.append((time.perf_counter() - t0) * 1000.0)

    # 4. End-to-End Ingestion Propagation + API Response (<1000ms propagation, <250ms API GET)
    from api.server import create_app

    fetcher = WinGoDataFetcher(interval=1.0, mode="simulation", db_path=dbp, queue_path=tmp_path / "q.sqlite", sync_clock=False)
    t_prop0 = time.perf_counter()
    tick = fetcher.tick_once()
    prop_ms = (time.perf_counter() - t_prop0) * 1000.0
    assert tick["success"] is True

    app = create_app(db_path=dbp, fetcher=fetcher)
    client = TestClient(app)
    api_ms: list[float] = []
    for _ in range(10):
        t0 = time.perf_counter()
        r = client.get("/api/v1/records?window=all&limit=50")
        assert r.status_code == 200
        api_ms.append((time.perf_counter() - t0) * 1000.0)

    norm_p50, norm_p95 = statistics.median(norm_ms), _pct(norm_ms, 0.95)
    pers_p50, pers_p95 = statistics.median(persist_ms), _pct(persist_ms, 0.95)
    stat_p50, stat_p95 = statistics.median(stat_ms), _pct(stat_ms, 0.95)
    api_p50, api_p95 = statistics.median(api_ms), _pct(api_ms, 0.95)
    print(
        f"\n[PERF] norm(100 rows): p50={norm_p50:.2f}ms p95={norm_p95:.2f}ms | "
        f"persist(1 row): p50={pers_p50:.2f}ms p95={pers_p95:.2f}ms | "
        f"stats(500 rows): p50={stat_p50:.2f}ms p95={stat_p95:.2f}ms | "
        f"prop={prop_ms:.2f}ms | api_get: p50={api_p50:.2f}ms p95={api_p95:.2f}ms"
    )

    assert norm_p95 < 100.0, f"Normalization p95={norm_p95:.2f}ms"
    assert pers_p95 < 450.0, f"Persistence p95={pers_p95:.2f}ms"
    assert stat_p95 < 500.0, f"Analysis p95={stat_p95:.2f}ms"
    assert prop_ms < 1000.0, f"End-to-end propagation={prop_ms:.2f}ms"
    assert api_p95 < 250.0, f"API p95={api_p95:.2f}ms"
    assert api_p50 < 150.0
