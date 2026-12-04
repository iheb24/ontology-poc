# ADR-009: Order History as a read model on the Events Stream

- Status: accepted
- Date: 2026-11-10
- Deciders: Platform team

## Context

The Order History page used to query the Orders DB directly with expensive
pagination queries. Read traffic was competing with order writes on the same
tables.

## Decision

The Order History service maintains its own read model by consuming order
events as they arrive.

- The Order History service reads from the Events Stream.
- The Platform team owns the Order History service.

This decision affects the Order History service.

## Consequences

History reads no longer touch the write path. The read model is eventually
consistent: newly placed orders can take a few seconds to appear in the
history page.
