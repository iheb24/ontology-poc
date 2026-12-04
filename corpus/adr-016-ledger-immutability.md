# ADR-016: Enforce append-only immutability on the Ledger DB datastore

- Status: accepted
- Date: 2026-11-04
- Deciders: Finance team

## Context

In-place updates to settled invoice records complicated financial audits and masked intermediate tax adjustments. The Finance team mandated an append-only ledger model.

## Decision

All adjustments in the Ledger DB datastore must be recorded as compensating append-only journal rows; in-place row updates and deletes are blocked at the schema layer.

- The Finance team owns the Ledger DB datastore.
- Billing reads from and writes to the Ledger DB datastore.

This decision affects the Ledger DB datastore.

## Consequences

Every financial state transition is fully auditable. Downstream invoice and tax components must issue explicit credit-note rows instead of mutating previously committed entries.
