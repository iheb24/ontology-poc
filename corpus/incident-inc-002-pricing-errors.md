# INC-002: Wrong prices returned after the Pricing Engine rollout

- Date: 2026-11-03
- Severity: SEV-3
- Duration: 3 hours

## Summary

After the Pricing Engine rollout, about 12% of carts were priced with a
discount rule that had been retired the previous week. Support flagged
customer complaints about totals changing between cart and checkout.

## Root Cause

INC-002 was caused by ADR-003. The Pricing Engine kept discount rules in an
in-memory cache that was never invalidated, so the retired rule kept being
applied until the component was restarted.

## Impact

INC-002 affects the Checkout service. Undercharged orders were honored;
overcharged customers were refunded the difference.

## Mitigation

The Pricing Engine was restarted to clear the stale rule, and the rule cache
now expires every 5 minutes as a stopgap. INC-002 was mitigated by ADR-010,
which introduced versioned discount rules so rule changes propagate without
restarts.
