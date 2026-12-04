# INC-004: Duplicate order-confirmation emails after a provider outage

- Date: 2026-10-08
- Severity: SEV-3
- Duration: 2 hours

## Summary

An SMTP provider outage followed by recovery caused some customers to receive
their order-confirmation email up to six times.

## Root Cause

INC-004 was caused by ADR-007. Messages accumulated while the provider was
down, and retries without any limit or idempotency key re-sent the backlog in
a burst when the provider recovered.

## Impact

INC-004 affects the Notifications service. Roughly 4,000 customers received
duplicates; spam complaints rose measurably that week.

## Mitigation

Retry limits and idempotency keys were added to the sending path as a hotfix.
No further ADR was needed.
