# INC-003: Search results stale during a pricing campaign

- Date: 2026-10-25
- Severity: SEV-2
- Duration: 58 minutes

## Summary

A pricing campaign went live while storefront search results kept showing the
old prices for almost an hour. Merchandising noticed from customer screenshots
before any alarm fired.

## Root Cause

INC-003 was caused by ADR-005. The reindexing job had last run just before the
campaign prices were published, so the changes sat unpublished until the next
scheduled run.

## Impact

INC-003 affects the Search service. Search showed outdated prices during the
campaign's first hour; catalog pages and checkout showed correct prices.

## Mitigation

The reindex was triggered manually to recover. INC-003 was mitigated by
ADR-008, which replaced the scheduled rebuild with event-driven reindexing.
