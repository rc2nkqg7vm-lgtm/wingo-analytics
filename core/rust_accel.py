"""Optional Rust PyO3 acceleration loader with safe pure-Python fallback."""

from __future__ import annotations

import os
from typing import Any, Optional

_wingo_rs: Optional[Any] = None
if os.environ.get("USE_WINGO_RUST", "1").strip() != "0":
    try:
        import wingo_rs as _mod

        _wingo_rs = _mod
    except ImportError:
        _wingo_rs = None

HAS_WINGO_RUST: bool = _wingo_rs is not None
wingo_rs: Optional[Any] = _wingo_rs
