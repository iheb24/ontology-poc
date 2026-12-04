# ADR-002: Add a local fallback and TTL jitter to the Session Cache

- Status: accepted
- Date: 2026-10-02
- Deciders: Platform team
- Supersedes: ADR-001
- Mitigates: INC-001

## Context

INC-001 showed that the Session Cache's new backing store had become a single
point of failure: one failover was enough to turn every session read into a
blocking call with no degradation path.

## Decision

The Session Cache keeps its network backing store but adds a short-lived
in-process fallback copy plus TTL jitter, so a failover degrades to stale
reads instead of hard timeouts.

ADR-002 supersedes ADR-001. ADR-002 mitigates INC-001. This decision affects
the Session Cache component.

## Consequences

Sessions may be served stale for up to the fallback TTL of 30 seconds during a
failover. The Platform team owns the Session Cache and remains on call for
its backing store. The extra memory per replica is bounded by the fallback
cache size cap of 10k entries.
