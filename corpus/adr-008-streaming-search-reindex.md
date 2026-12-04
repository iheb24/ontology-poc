# ADR-008: Stream-based reindexing for the Search Indexer

- Status: accepted
- Date: 2026-10-27
- Deciders: Growth team
- Supersedes: ADR-005
- Mitigates: INC-003

## Context

INC-003 made the freshness cost of ADR-005 visible to customers: a pricing
campaign went live on the storefront while search results still showed the
old prices for almost an hour.

## Decision

The Search Indexer stops doing hourly full-snapshot rebuilds and instead
consumes catalog change events as they arrive.

ADR-008 supersedes ADR-005. ADR-008 mitigates INC-003.

- The Search Indexer reads from the Events Stream.
- The Search Indexer writes to the Search Index.

This decision affects the Search Indexer component.

## Consequences

Search freshness drops from up to an hour to seconds. The Search Indexer now
lags whenever the Events Stream lags, so stream health becomes part of the
search freshness story.
