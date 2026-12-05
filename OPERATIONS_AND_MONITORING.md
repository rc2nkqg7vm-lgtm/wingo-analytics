# Operations, Watchdog Circuit Breakers, Notifications & Observability

## Operations & Telemetry Modules
### `operations/watchdog.py` (258 lines)
- Class `ComponentState` (L20): `to_dict`
- Class `WatchdogManager` (L44): `__init__`, `register_component`, `heartbeat`, `record_success`, `record_failure`, `can_execute`, `set_mode`, `evaluate_health`, `start_background_monitor`, `stop_background_monitor`
### `operations/notifications.py` (128 lines)
- Class `NotificationManager` (L23): `__init__`, `add_callback`, `emit_alert`, `_send_webhook`, `acknowledge_alert`, `list_alerts`
### `services/system_monitor.py` (267 lines)
- Top-level functions: `reset_system_monitor` (L39), `new_correlation_id` (L51), `inc_counter` (L55), `record_latency` (L60), `record_error_event` (L67), `record_inference_event` (L80), `_quantiles` (L109), `_collect_nvml_gpu_metrics` (L128), `_collect_resource_metrics` (L169), `get_system_snapshot` (L212), `render_prometheus_metrics` (L232)
### `api/server.py` (595 lines)
- Class `ParameterUpdatePayload` (L56)
- Class `BackupCreatePayload` (L64)
- Class `BenchmarkRunPayload` (L69)
- Class `AlertAckPayload` (L79)
- Class `_SlidingRateLimiter` (L84): `__init__`, `allow`
- Top-level functions: `_serialize_records` (L103), `create_app` (L120)

## Watchdog & Observability
- `WatchdogManager` monitors consecutive ingestion/worker failures, trips circuit breakers, manages cooldown windows, and persists alerts into `alert_history`.
- FastAPI (`api/server.py`) serves `30` endpoints including `/health/live`, `/health/ready`, and Prometheus `/metrics` (`prometheus-client==0.26.0`).
