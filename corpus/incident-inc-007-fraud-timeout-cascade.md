# INC-007: Checkout timeout cascade from synchronous fraud scoring

- Date: 2026-10-14
- Severity: SEV-1
- Duration: 38 minutes

## Summary

Between 18:12 UTC and 18:50 UTC, 45% of Checkout order submissions timed out waiting on pre-payment fraud evaluation. Fraud rule lookups saturated database connections during an evening promotion.

## Root Cause

INC-007 was caused by ADR-012. Synchronous screening forced Checkout to wait for the Fraud Scorer on every cart submission, and a missing index on the Risk Rules DB drove query latency past the Checkout client timeout.

## Impact

INC-007 affects the Checkout service and the Fraud service. Order completion dropped sharply for 38 minutes before traffic was shed.

## Mitigation

INC-007 was mitigated by ADR-013, which added an asynchronous fallback path to the Fraud Scorer whenever Risk Rules DB latency exceeds 120 ms.
