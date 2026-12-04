# ADR-001: Move the Session Cache from in-process memory to Sessions Redis

- Status: accepted
- Date: 2026-09-14
- Deciders: Platform team

## Context

The Checkout service stores user session state in process-local memory through
the Session Cache component. Every deploy wipes active sessions, and Checkout
cannot scale past one replica because requests randomly land on instances that
do not hold the caller's session.

The Session Cache component is owned by the Platform team.

## Decision

The Session Cache component stops using process-local memory and instead uses
the Sessions Redis datastore as its backing store.

Concretely:

- The Session Cache depends on Sessions Redis.
- The Session Cache reads from Sessions Redis.
- The Session Cache writes to Sessions Redis.
- The Platform team owns the Sessions Redis datastore.

This decision affects the Session Cache component and, transitively, every
service that depends on the Session Cache.

## Consequences

Session state survives deploys and is shared across replicas. The trade-off is
a new hard dependency: if Sessions Redis is unavailable, the Session Cache
cannot serve reads. We accept this because Sessions Redis runs with automatic
replica failover.

Alternatives considered: sticky sessions at the load balancer (rejected, they
still break on deploys) and client-side encrypted cookies (rejected, session
payloads are too large).
