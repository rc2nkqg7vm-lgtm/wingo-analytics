# Security, RBAC, Audit Trail & Compliance Governance

## Security Modules
### `operations/auth.py` (136 lines)
- Class `RBACManager` (L40): `__init__`, `create_or_update_user`, `authenticate_token`, `authenticate_password`, `has_permission`, `has_any_users`, `log_audit_event`
- Top-level functions: `hash_password` (L19), `verify_password` (L25), `hash_api_token` (L36)
### `operations/parameters.py` (181 lines)
- Class `ParameterSpec` (L19): `to_dict`
- Class `ParameterManager` (L51): `__init__`, `_load_latest_from_db`, `_validate`, `get`, `get_all`, `set_parameter`, `get_history`
### `exports/csv_export.py` (36 lines)
- Top-level functions: `_sanitize_csv_cell` (L11), `_sanitize_csv_dataframe` (L20), `export_normalized_csv` (L29), `export_frequency_table_csv` (L34)
### `tests/test_stage14_security_properties.py` (76 lines)
- Class `TestPropertyInvariants` (L16): `test_yaarwin_rollover_distance_roundtrip`, `test_csv_formula_dde_neutralized`
- Class `TestSecurityAndGovernanceAudit` (L49): `test_no_insecure_tls_or_hardcoded_secret_patterns`, `test_ist_to_utc_always_aware_utc`

## Security Controls Verified
1. **TLS Strictness:** Static AST enforcement across Python files guarantees `verify=True` (zero `verify=False` calls anywhere in the repository).
2. **RBAC Role Hierarchy (`users_rbac`, `ROLE_RANK`):**

| Role | Rank |
|---|---|
| `Viewer` | `1` |
| `Operator` | `2` |
| `Admin` | `3` |

3. **Credential & Session Integrity:** PBKDF2 hashing and signed session verification in `operations/auth.py`.
4. **CSV Formula-Injection Defense (`exports/csv_export.py`):** `_sanitize_csv_cell` escapes dangerous leading formula characters (`=`, `+`, `-`, `@`, `\t`, `\r`).
5. **Immutable Audit Ledger (`audit_events`):** Logs parameter mutations, model promotions/rollbacks, backups, restores, process Stop-All / Kill Switch invocations, and RBAC changes.
6. **Live-Only Signal Integrity & Honest Forecasting:** Simulation/synthetic RNG fallback is excluded from live ingestion and live UI (`include_simulation_fallback=False` default); live Next-1 & Next-5 forecasts disclose out-of-sample holdout metrics alongside `50%`/`10%` Null baselines with zero staking or wagering endpoints.
