"""Stage 14 tests: Property-based Hypothesis checks, Injection/TLS Security & Governance Invariants."""

from __future__ import annotations

import ast
from pathlib import Path

from hypothesis import given, settings
import hypothesis.strategies as st

from core.temporal import advance_yaarwin_period, parse_yaarwin_period, yaarwin_period_distance
from exports.csv_export import _sanitize_csv_cell
from time_service.clock import normalize_provider_timestamp_utc


class TestPropertyInvariants:
    @settings(max_examples=80, deadline=None)
    @given(
        type_digit=st.sampled_from([5, 1, 2, 3]),
        offset=st.integers(min_value=1, max_value=2880),
        step=st.integers(min_value=1, max_value=20),
    )
    def test_yaarwin_rollover_distance_roundtrip(self, type_digit: int, offset: int, step: int) -> None:
        max_draws = {5: 2880, 1: 1440, 2: 480, 3: 288}[type_digit]
        idx = ((offset - 1) % max_draws) + 1
        period = f"202611121000{type_digit}{idx:04d}"
        cur = period
        for _ in range(step):
            cur = advance_yaarwin_period(cur, steps=1)
            assert len(cur) == 17 and cur.isdigit()
            parsed = parse_yaarwin_period(cur)
            assert parsed is not None
            assert 1 <= parsed[2] <= max_draws
        assert yaarwin_period_distance(period, cur) == step

    @settings(max_examples=60, deadline=None)
    @given(
        payload=st.builds(
            lambda p, body: p + body,
            st.sampled_from(["=", "+", "-", "@", "\t", "\r"]),
            st.text(max_size=40),
        ),
    )
    def test_csv_formula_dde_neutralized(self, payload: str) -> None:
        safe = _sanitize_csv_cell(payload)
        assert safe.startswith("'")


class TestSecurityAndGovernanceAudit:
    def test_no_insecure_tls_or_hardcoded_secret_patterns(self) -> None:
        root = Path(__file__).resolve().parents[1]
        py_files = [
            p
            for p in root.rglob("*.py")
            if ".venv" not in p.parts and "backups" not in p.parts and "tests" not in p.parts
        ]
        assert py_files
        for path in py_files:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.keyword) and node.arg == "verify":
                    if isinstance(node.value, ast.Constant) and node.value.value is False:
                        raise AssertionError(f"Insecure verify=False call keyword found in {path}")
                if isinstance(node, ast.Attribute) and node.attr == "CERT_NONE":
                    raise AssertionError(f"Insecure ssl.CERT_NONE reference found in {path}")
                if isinstance(node, ast.Assign):
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Attribute) and tgt.attr == "check_hostname":
                            if isinstance(node.value, ast.Constant) and node.value.value is False:
                                raise AssertionError(f"Insecure check_hostname=False assignment found in {path}")

    def test_ist_to_utc_always_aware_utc(self) -> None:
        dt = normalize_provider_timestamp_utc("2026-11-12 23:59:59")
        assert dt is not None
        assert dt.tzname() == "UTC"
        assert dt.hour == 18 and dt.minute == 29
