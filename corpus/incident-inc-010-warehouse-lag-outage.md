# INC-010: Analytics dashboard lag during event schema evolution

- Date: 2026-11-19
- Severity: SEV-3
- Duration: 4 hours

## Summary

Internal revenue and funnel dashboards froze at 09:00 UTC values for four hours while order volume continued normally on the storefront.

## Root Cause

INC-010 was caused by ADR-015. An unannounced optional field in upstream order events failed strict Avro validation inside the Event Warehouse Loader, halting stream consumption.

## Impact

INC-010 affects the Analytics service, leaving internal reporting dashboards stale during the morning executive review.

## Mitigation

The Growth team relaxed unknown-field handling in the Event Warehouse Loader consumer and replayed the four-hour offset window from the Events Stream.
