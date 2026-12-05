import pandas as pd
from datetime import datetime, timezone
from ml.live_predictor import LivePredictionEngine

def test_no_gamblers_fallacy_inversion_on_streak():
    """Verify that a streak of Bigs does NOT cause the engine to invert to Small with high confidence."""
    engine = LivePredictionEngine(gpu_mode="default", prefer_gpu=False)

    # 40 historical draws ending with a streak of 6 Big numbers
    base_nums = [2, 3, 7, 1, 8, 4, 6, 2, 8, 3, 7, 4, 1, 2, 0, 3, 4, 5, 2, 1, 3, 4, 2, 1, 3, 0, 2, 1, 3, 4, 2, 1, 3, 4, 7, 8, 9, 8, 7, 9]
    periods = [f"2026112010005{i:04d}" for i in range(len(base_nums))]
    df = pd.DataFrame({
        "period": periods,
        "number": base_nums,
        "big_small": ["Big" if n >= 5 else "Small" for n in base_nums],
        "colors": ["red" if n % 2 == 0 else "green" for n in base_nums],
        "timestamp_utc": [datetime.now(timezone.utc).isoformat()] * len(base_nums),
        "channel_id": ["yaarwin_30s"] * len(base_nums),
    })

    # Fit fast core
    engine.fit_fast_preview(df)
    forecast = engine.predict_multi_horizon(df, steps=1)
    next_1 = forecast.get("next_1") or {}
    print(f"\nNext-1 after streak of Bigs: {next_1.get('predicted_size')} (Prob: {next_1.get('predicted_size_prob')})")
    print(f"Top digit: #{next_1.get('predicted_digit')} (Prob: {next_1.get('predicted_digit_prob')})")

    # In a streak of Bigs, it must NOT output Small with > 65% confidence (Gambler's Fallacy trap)
    assert next_1.get("predicted_size") == "Big" or next_1.get("predicted_size_prob", 0.5) < 0.60

def test_predictions_not_locked_to_small_and_one():
    """Verify that predictions are dynamic across different draw contexts and not permanently locked."""
    engine = LivePredictionEngine(gpu_mode="default", prefer_gpu=False)

    # Context A: Ending with Small streak
    nums_small = [7, 8, 6, 2, 3, 1, 0, 2, 3, 1, 2, 7, 8, 9, 6, 7, 8, 2, 3, 1, 4, 2, 1, 0, 3, 2, 1, 4, 3, 2, 1, 0, 2, 1, 3, 1, 2, 0, 1, 2]
    df_small = pd.DataFrame({
        "period": [f"2026112010005{i:04d}" for i in range(len(nums_small))],
        "number": nums_small,
        "big_small": ["Big" if n >= 5 else "Small" for n in nums_small],
        "colors": ["red" if n % 2 == 0 else "green" for n in nums_small],
        "timestamp_utc": [datetime.now(timezone.utc).isoformat()] * len(nums_small),
        "channel_id": ["yaarwin_30s"] * len(nums_small),
    })
    engine.fit_fast_preview(df_small)
    res_small = engine.predict_multi_horizon(df_small, steps=1)
    call_small = res_small["next_1"]["predicted_size"]
    p_big_small_ctx = res_small["next_1"]["prob_big"]

    # Context B: Ending with Big streak
    nums_big = [1, 2, 3, 0, 2, 1, 4, 3, 2, 1, 0, 2, 1, 3, 1, 2, 0, 1, 2, 3, 4, 2, 1, 0, 3, 2, 1, 7, 8, 9, 8, 7, 9, 8, 7, 9, 8, 9, 7, 8]
    df_big = pd.DataFrame({
        "period": [f"TEST_20261120_{i:04d}" for i in range(len(nums_big))],
        "number": nums_big,
        "big_small": ["Big" if n >= 5 else "Small" for n in nums_big],
        "colors": ["red" if n % 2 == 0 else "green" for n in nums_big],
        "timestamp_utc": [datetime.now(timezone.utc).isoformat()] * len(nums_big),
        "channel_id": ["yaarwin_30s"] * len(nums_big),
    })
    engine.fit_fast_preview(df_big)
    res_big = engine.predict_multi_horizon(df_big, steps=1)
    call_big = res_big["next_1"]["predicted_size"]
    p_big_big_ctx = res_big["next_1"]["prob_big"]

    print(f"\nContext Small streak -> Call: {call_small} (P(Big)={p_big_small_ctx:.4f})")
    print(f"Context Big streak   -> Call: {call_big} (P(Big)={p_big_big_ctx:.4f})")
    assert p_big_big_ctx > p_big_small_ctx, f"Big context P(Big) {p_big_big_ctx:.4f} should exceed Small context {p_big_small_ctx:.4f}"
    assert call_big != call_small or abs(p_big_big_ctx - p_big_small_ctx) > 0.10, "Model fails to distinguish Big vs Small streaks"
