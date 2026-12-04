# Rate Limiting and Backpressure Guidelines

Edge and internal protection rules to prevent localized slowdowns from exhausting shared pools.

## Edge Quotas

Public API consumers are throttled per API key using sliding-window token buckets at the edge proxy. Burst allowances are capped at 2x sustained rate limits.

## Internal Timeouts and Retries

Synchronous service-to-service calls enforce explicit connect and read timeouts plus jittered exponential backoff capped at two retries. Unbounded retry loops are banned because they amplify downstream database contention.

## Circuit Breakers

When downstream error rates exceed 25% over 20 requests, callers open circuit breakers and serve degraded fallback responses where domain rules allow.
