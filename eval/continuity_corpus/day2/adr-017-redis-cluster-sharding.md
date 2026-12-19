# ADR-017: Partition Session Cache across Sessions Redis cluster shards

- Status: accepted
- Date: 2026-12-05
- Deciders: Platform team
- Supersedes: ADR-002

## Context

Checkout traffic growth pushed the single-primary Sessions Redis topology near
connection saturation during peak shopping windows, even with the in-process
fallback from ADR-002.

## Decision

ADR-017 supersedes ADR-002. The Session Cache partitions session keys across
Sessions Redis cluster shards by hashed user ID, reducing cross-AZ read
latency and enabling Checkout to tighten its cart-to-order p99 SLO to 250 ms.

- The Session Cache depends on Sessions Redis.
- The Session Cache reads from Sessions Redis.
- The Session Cache writes to Sessions Redis.

This decision affects the Session Cache component and the Checkout service.

## Consequences

Checkout p99 cart-to-order latency drops under 250 ms. The Platform team
operates the sharded Sessions Redis cluster.
