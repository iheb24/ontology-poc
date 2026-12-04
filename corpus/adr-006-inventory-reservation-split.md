# ADR-006: Split stock reservation out of the Inventory service

- Status: accepted
- Date: 2026-09-02
- Deciders: Logistics team

## Context

Flash sales drove reservation throughput past what the Inventory service
could handle while also serving availability reads. Reservation writes were
starving reads during peaks.

## Decision

Reservation logic moves out of the Inventory service into a dedicated Stock
Reservation Worker component that scales independently.

- The Stock Reservation Worker reads from the Inventory DB.
- The Stock Reservation Worker writes to the Inventory DB.
- The Inventory service depends on the Stock Reservation Worker.

This decision affects the Stock Reservation Worker component.

## Consequences

Reservations scale independently of availability reads. The trade-off is a
race window: between the availability read and the worker's reservation write,
stock can shift. We accepted this window because it is small outside flash
sales.
