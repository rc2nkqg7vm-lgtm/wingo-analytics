# Security, RBAC, Audit Trail & Compliance Governance

## Security Modules
- `operations/auth.py` — `RBACManager` (`create_or_update_user`, `authenticate_token`, `authenticate_password`, `has_permission`, `has_any_users`, `log_audit_event`), `hash_password` (PBKDF2), `verify_password`, `hash_api_token` (SHA-256).
- `core/security.py` — Secret pattern redaction (`sanitize_log_message`, `mask_sensitive_data`), password assignment masking, and token generation (`generate_enterprise_token`).
- `operations/parameters.py` — `ParameterManager`, `validate_external_url` (SSRF check rejecting loopback/private/link-local hosts and non-`http`/`https` schemes on `target_website`, `api_endpoint_url`, and webhook targets).
- `exports/csv_export.py` — Shared OWASP CSV/DDE formula neutralization (`_sanitize_csv_cell`, `_sanitize_csv_dataframe`) covering leading whitespace/newlines before `=`, `+`, `-`, `@`, `\t`, `\r`.
- `api/server.py` — `_SlidingRateLimiter`, tunnel secret validation (`X-WinGo-Tunnel-Secret`), `WINGO_PUBLIC_HARDENED` enforcement, early rejection security headers, and `audit_events` logging on sensitive operations (`/api/v1/system/kill`, `/api/v1/parameters`, backups).
- `cloudflare/wingo-web/` — Edge CSP v3 with per-request script nonces, SHA-384 SRI static assets, Turnstile verification, Firebase RS256 JWT validation, signed `__Host-wingo_session` HttpOnly cookies, same-origin CSRF checks, Cloudflare Access JWT verification, and timestamped HMAC `/internal/publish` ingestion.

## Security Controls Summary
1. **TLS Strictness:** Static AST checks across Python source files enforce `verify=True` (no `verify=False` or unverified SSL contexts).
2. **RBAC Role Hierarchy (`users_rbac`):** `Viewer (1) < Operator (2) < Admin (3)` in Python; `viewer < operator < admin < owner` in Cloudflare Worker (`resolveUserRole`, `canAccessAdminRoute`).
3. **XSS & LaTeX Injection Defense:** `dashboard/model_benchmark_view.py` HTML-escapes dynamic labels (`html.escape`), `exports/narrative_report.py` preserves structured HTML section boundaries, and `exports/latex_report.py` escapes LaTeX specials cleanly.
4. **Telegram Safety:** `services/telegram_bot.py` and `services/alert_dispatcher.py` escape user-controlled Markdown characters, restrict bot commands to configured `TELEGRAM_ALLOWED_CHATS` when set, and persist `/off` muted chat state cleanly.
5. **Upload Limits:** `core/ingest.py` validates filenames and enforces workbook row/size limits to mitigate XLSX ZIP expansion attacks.
