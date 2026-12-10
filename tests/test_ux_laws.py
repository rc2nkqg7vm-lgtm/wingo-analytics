from __future__ import annotations

import pandas as pd

from core.ingest import infer_channel_from_filename, normalize_records


def test_postel_messy_inputs_clean_output_and_preserve_raw() -> None:
    raw = pd.DataFrame({
        "period": [" #20261210100050001.0 ", "20261210100050002", "20261210100050003"],
        "number": ["7.0", "#0", "digit 5"],
        "big_small": ["B", "small (0-4)", "LARGE"],
        "colors": ["G", "🔴 + 🟣", "Green, V"],
    })
    df, _notes = normalize_records(raw)
    assert df["period"].tolist() == ["20261210100050001", "20261210100050002", "20261210100050003"]
    assert df["number"].tolist() == [7, 0, 5]
    assert df["big_small"].tolist() == ["Big", "Small", "Big"]
    assert df["colors"].tolist() == ["green", "red|violet", "green|violet"]
    assert df["_raw_period"].tolist()[0].strip() == "#20261210100050001.0"
    assert df["_raw_number"].tolist()[2] == "digit 5"


def test_postel_rejects_out_of_range_or_negative_digits() -> None:
    raw = pd.DataFrame({"period": ["P1", "P2", "P3"], "number": ["-3", "12", "abc"]})
    df, _ = normalize_records(raw)
    assert df["number"].isna().all()


def test_tesler_auto_derives_missing_big_small_and_colors_from_digit() -> None:
    raw = pd.DataFrame({"period": ["P0", "P5", "P8"], "number": [0, 5, 8]})
    df, notes = normalize_records(raw)
    assert df["big_small"].tolist() == ["Small", "Big", "Big"]
    assert df["colors"].tolist() == ["red|violet", "green|violet", "red"]
    assert any("auto-derived" in n.lower() for n in notes)


def test_tesler_preserves_explicit_invalid_tokens() -> None:
    raw = pd.DataFrame({
        "period": ["P1", "P2"],
        "number": [1, 8],
        "colors": ["green", "amber"],
    })
    df, _ = normalize_records(raw)
    assert df["colors"].tolist() == ["green", ""]
    assert df["_invalid_color_tokens"].tolist()[1] == "amber"


def test_tesler_infer_channel_from_filename() -> None:
    assert infer_channel_from_filename("export_wingo_1m_feb.csv") == "wingo_1m"
    assert infer_channel_from_filename("history_30s.xlsx") == "wingo_30s"
    assert infer_channel_from_filename("arbitrary.csv") == "wingo_30s"
