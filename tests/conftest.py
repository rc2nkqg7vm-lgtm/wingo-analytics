"""Shared pytest fixtures for WinGo Analytics tests."""

from __future__ import annotations

import gc
import os

# Enforce single-threaded OpenMP / BLAS pools before native extensions load (prevents CI SIGABRT 134)
for _env_k, _env_v in (
    ("OMP_NUM_THREADS", "1"),
    ("OPENBLAS_NUM_THREADS", "1"),
    ("MKL_NUM_THREADS", "1"),
    ("NUMEXPR_NUM_THREADS", "1"),
    ("VECLIB_MAXIMUM_THREADS", "1"),
    ("KMP_DUPLICATE_LIB_OK", "TRUE"),
):
    os.environ.setdefault(_env_k, _env_v)

import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from core.ingest import make_synthetic_history, normalize_records  # noqa: E402
from core.validation import validate_records  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def _shutdown_background_workers_after_session():
    """Stop any background trainer/fetcher/GPU worker threads before interpreter teardown."""
    yield
    try:
        import services.live_trainer as lt_mod

        with lt_mod._TRAINER_LOCK:
            trainers = list({*lt_mod._TRAINER_SINGLETONS.values(), *lt_mod._ACTIVE_TRAINERS})
            lt_mod._TRAINER_SINGLETONS.clear()
        for tr in trainers:
            try:
                tr.stop()
            except Exception:
                pass
    except Exception:
        pass

    try:
        import services.fetcher as f_mod

        with f_mod._GLOBAL_FETCHER_LOCK:
            fetchers = list(f_mod._FETCHERS_BY_DB.values())
            f_mod._FETCHERS_BY_DB.clear()
        for ft in fetchers:
            try:
                ft.stop()
            except Exception:
                pass
    except Exception:
        pass

    try:
        import compute.gpu_manager as gm_mod

        if gm_mod._MANAGER_SINGLETON is not None:
            gm_mod._MANAGER_SINGLETON.shutdown()
        gm_mod.safe_cuda_cleanup()
    except Exception:
        pass

    gc.collect()


@pytest.fixture()
def sample_df() -> pd.DataFrame:
    """200 synthetic records (seed=7), raw — not yet normalized."""
    return make_synthetic_history(200, seed=7)


@pytest.fixture()
def small_df() -> pd.DataFrame:
    """20 synthetic records (seed=99), raw."""
    return make_synthetic_history(20, seed=99)


@pytest.fixture()
def empty_df() -> pd.DataFrame:
    """DataFrame with the correct columns but zero rows."""
    return pd.DataFrame(columns=["period", "number", "big_small", "colors"])


@pytest.fixture()
def validated_df(sample_df: pd.DataFrame) -> pd.DataFrame:
    """sample_df run through normalize → validate; only the clean frame."""
    normalized, _notes = normalize_records(sample_df)
    clean, _issues, _summary = validate_records(normalized)
    return clean
