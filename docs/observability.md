# Observability

FreshGuard AI uses structured JSON logs and a process-local metrics collector.
Request IDs are generated or validated by `RequestLoggingMiddleware`, returned
as `X-Request-ID`, placed in ASGI request state, and propagated through async
context into service logs.

The `GET /metrics` endpoint returns aggregate request totals, HTTP error
statuses, bounded latency buckets, prediction operation and record counts,
per-model inference call counts/latency/failures, model-loading attempts, and
the current model readiness snapshot. It does not expose API keys, client IPs,
or prediction records. Prediction logs contain operation, batch size, outcome,
duration, request ID, and exception class only.

Metrics are intentionally stored in memory with fixed dimensions and reset on
process restart. Each worker maintains its own counters, so production
multi-worker deployments should scrape each worker or forward these aggregates
through a CloudWatch/OTel exporter. The JSON schema and bounded metric names
provide a stable adapter point without making the API depend on an exporter.
