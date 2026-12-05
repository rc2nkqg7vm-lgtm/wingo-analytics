import json
import time
from pathlib import Path
from database.repository import DrawRingBuffer
from services.live_trainer import load_live_forecast_snapshot

def test_draw_ring_buffer_latency():
    ring = DrawRingBuffer(maxlen=500)
    # Populate with 500 mock draws
    mock_draws = [
        {
            "period": f"2026112010005{i:04d}",
            "number": i % 10,
            "big_small": "Big" if (i % 10) >= 5 else "Small",
            "colors": "red" if (i % 2 == 0) else "green",
            "channel_id": "yaarwin_30s",
        }
        for i in range(500)
    ]
    ring.push_many(mock_draws)

    # Measure to_dataframe latency over 20 iterations
    t0 = time.perf_counter()
    for _ in range(20):
        df = ring.to_dataframe(limit=300)
    avg_latency_ms = ((time.perf_counter() - t0) / 20.0) * 1000.0

    print(f"\nDrawRingBuffer to_dataframe avg latency: {avg_latency_ms:.3f} ms")
    assert len(df) == 300
    assert avg_latency_ms < 2.0, f"Ring buffer conversion too slow: {avg_latency_ms:.3f} ms (expected < 2ms)"

def test_snapshot_read_latency(tmp_path: Path):
    ckpt_path = Path("models/checkpoints/live_forecast_latest.json")
    if not ckpt_path.exists():
        ckpt_path = tmp_path / "live_forecast_latest.json"
        ckpt_path.write_text(
            json.dumps(
                {
                    "generated_at_ist": "2026-12-05 12:00:00 IST (UTC+05:30)",
                    "predictions": [{"horizon": 1, "period": "20261205100050001", "predicted_size": "Big"}],
                }
            ),
            encoding="utf-8",
        )

    t0 = time.perf_counter()
    for _ in range(10):
        snap = load_live_forecast_snapshot(ckpt_path)
    avg_latency_ms = ((time.perf_counter() - t0) / 10.0) * 1000.0

    print(f"\nForecast snapshot load avg latency: {avg_latency_ms:.3f} ms")
    assert snap is not None
    assert avg_latency_ms < 15.0, f"Snapshot load too slow: {avg_latency_ms:.3f} ms"
