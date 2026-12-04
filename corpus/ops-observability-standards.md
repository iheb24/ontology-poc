# Observability and Telemetry Standards

Minimum logging, metrics, and distributed tracing requirements for all production services.

## Structured Logs

All services emit single-line JSON logs to stdout containing timestamp, severity, trace ID, request ID, and normalized route template. PII fields must be hashed or omitted before serialization.

## Golden Signals

Every HTTP and queue worker exposes latency histograms, request throughput, error counts split by status class, and connection pool saturation gauges.

## Distributed Tracing

Inbound edge requests propagate W3C traceparent headers across synchronous RPC calls and asynchronous queue messages so multi-service latency spikes remain traceable end to end.
