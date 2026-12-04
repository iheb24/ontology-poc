# External Vendor SLA and Failover Policy

Expectations for third-party payment, email delivery, and parcel carrier integrations.

## Timeout Budgets

Third-party HTTP integrations sit behind dedicated bulkhead worker pools with strict 2-second timeouts so vendor stalls never starve core checkout or billing threads.

## Degraded Operation

Non-critical vendor notifications queue asynchronously for delayed retry, while customer-facing carrier quotes fall back to cached rate tables during upstream outages.

## Quarterly Reviews

Vendor uptime reports and p95 response times are audited quarterly against contractual SLA thresholds before contract renewals.
