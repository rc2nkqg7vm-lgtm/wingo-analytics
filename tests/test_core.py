import pandas as pd

from core.analysis import number_distribution, transition_analysis
from core.ingest import make_synthetic_history, normalize_records
from core.validation import validate_records


def test_synthetic_data_normalizes_and_validates():
    raw = make_synthetic_history(200, seed=7)
    normalized, notes = normalize_records(raw)
    clean, issues, summary = validate_records(normalized)
    assert len(clean) == 200
    assert summary["rows_excluded"] == 0
    assert issues.empty


def test_duplicate_period_is_excluded():
    raw = pd.DataFrame({
        "period": ["1", "1", "2", "2", "3"],
        "number": [1, 2, 3, 3, 4],
        "big_small": ["Small", "Small", "Small", "Small", "Small"],
        "colors": ["green", "red", "green", "green", "red"],
    })
    normalized, _ = normalize_records(raw)
    clean, issues, summary = validate_records(normalized)
    assert len(clean) == 3
    assert summary["rows_excluded"] == 2
    joined = " ".join(issues["issue"].tolist())
    assert "Conflicting duplicate" in joined
    assert "Duplicate period ID" in joined


def test_number_counts_sum_to_sample_size():
    normalized, _ = normalize_records(make_synthetic_history(123, seed=3))
    clean, _, _ = validate_records(normalized)
    table, result = number_distribution(clean)
    assert int(table["count"].sum()) == 123
    assert result["n"] == 123


def test_transition_count_is_n_minus_one():
    normalized, _ = normalize_records(make_synthetic_history(50, seed=9))
    clean, _, _ = validate_records(normalized)
    matrix, result = transition_analysis(clean)
    assert int(matrix.to_numpy().sum()) == 49
    assert result["transitions"] == 49
