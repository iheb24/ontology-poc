# INC-008: Stale shipping quotes during regional carrier tariff rollout

- Date: 2026-11-01
- Severity: SEV-2
- Duration: 3 hours

## Summary

Customers in two European zones were quoted outdated express delivery rates for three hours after a carrier tariff change took effect. Shipping margins dropped on 420 dispatched parcels.

## Root Cause

INC-008 was caused by ADR-014. The scheduled refresh job for the Carrier Rates DB failed silently after a schema mismatch, leaving the Shipping Estimator serving cached rates from the prior week.

## Impact

INC-008 affects the Fulfillment service, which generated labels using underpriced carrier quotes until the rate table was manually reloaded.

## Mitigation

The Logistics team added a staleness alert on the Carrier Rates DB refresh timestamp and re-ran the tariff import job.
