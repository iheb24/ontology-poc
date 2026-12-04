# ADR-004: Publish order events through an Outbox Relay

- Status: accepted
- Date: 2026-08-05
- Deciders: Platform team

## Context

Services that want to react to new orders today poll the Orders DB, which
couples them to its schema and adds load. We want an event stream without
giving up transactional guarantees on order writes.

## Decision

Order writes keep landing in the Orders DB, and a new Outbox Relay component
tails the outbox table and publishes order events.

- The Outbox Relay reads from the Orders DB.
- The Outbox Relay writes to the Events Stream.
- The Platform team owns the Outbox Relay.

This decision affects the Outbox Relay component.

## Consequences

Producers and consumers are decoupled. The accepted trade-off is a crash
window: if the Outbox Relay is down, events pile up unpublished until it
recovers. We accept this because relays catch up automatically.
