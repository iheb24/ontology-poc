# INC-006: Order history gap after an Orders DB failover

- Date: 2026-11-29
- Severity: SEV-3
- Duration: 40 minutes

## Summary

For 40 minutes, newly placed orders did not appear on the past-orders page.
Support received "my order disappeared" tickets while orders were in fact
succeeding.

## Root Cause

INC-006 was caused by ADR-004. A database failover stopped event publication
for 40 minutes, and the design had explicitly accepted that crash window:
events piled up unpublished until the relay recovered.

## Impact

INC-006 affects the Order History service. No orders were lost; the history
page was simply behind until the backlog drained.

## Mitigation

The relay was restarted and drained the backlog automatically. A lag alarm on
unpublished events was added so the next gap pages instead of surprising
support.
