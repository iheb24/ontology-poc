# INC-001: Checkout latency spike during a failover of the session store

- Date: 2026-09-28
- Severity: SEV-2
- Duration: 47 minutes

## Summary

At 14:07 UTC, Checkout p99 latency jumped from 400 ms to over 30 seconds and
stayed there until 14:54 UTC. Roughly 60% of checkout attempts timed out.

## Root Cause

INC-001 was caused by ADR-001. When the session store's primary failed over at
14:07, every session read blocked on the unreachable primary until the
client-side timeout fired, stalling request handling end to end.

## Impact

INC-001 affects the Checkout service. Checkout was effectively unusable for 47
minutes; support tickets spiked and the daily revenue target was missed.

## Mitigation

INC-001 was mitigated by ADR-002, which added a short-lived in-process
fallback copy plus TTL jitter, so a failover now degrades to stale reads
instead of timeouts. The Platform team also shortened the failover detection
window.
