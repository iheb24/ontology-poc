# INC-005: Flash-sale oversell due to a reservation race

- Date: 2026-11-27
- Severity: SEV-1
- Duration: 25 minutes

## Summary

During a flash sale, 312 orders were accepted for items that were out of
stock. Fulfillment had to cancel and refund them the same evening.

## Root Cause

INC-005 was caused by ADR-006. Availability reads and reservation writes had
been split apart, and under flash-sale load the read answered "in stock" for
stock the worker had just reserved for someone else.

## Impact

INC-005 affects the Inventory service. INC-005 affects the Checkout service,
which accepted payments for orders that could not be fulfilled. 312
cancellations and one trending social-media thread.

## Mitigation

Reservations were made atomic with availability checks as a hotfix the same
day. A follow-up design for contention-aware reservation is under discussion.
