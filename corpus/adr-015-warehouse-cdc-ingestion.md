# ADR-015: Stream order events into Analytics Warehouse via Event Warehouse Loader

- Status: accepted
- Date: 2026-10-29
- Deciders: Growth team

## Context

Nightly SQL dumps from production databases competed with live order traffic and left Analytics dashboards up to 24 hours behind. The Growth team moved reporting ingestion onto the event bus.

## Decision

The Event Warehouse Loader component consumes domain events continuously and loads curated tables for Analytics.

- The Event Warehouse Loader reads from the Events Stream datastore.
- The Event Warehouse Loader writes to the Analytics Warehouse datastore.
- Analytics depends on the Event Warehouse Loader.
- The Growth team owns the Event Warehouse Loader and the Analytics Warehouse datastore.

This decision affects the Event Warehouse Loader component.

## Consequences

Reporting freshness improves from 24 hours to a few minutes. Analytics freshness now depends directly on Event Warehouse Loader consumer throughput and schema compatibility on the Events Stream.
