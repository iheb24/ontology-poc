# ADR-005: Hourly batch reindexing for the Search Index

- Status: accepted
- Date: 2026-08-19
- Deciders: Growth team

## Context

Search results must reflect catalog changes. The catalog changes a few times
per day, and a simple scheduled job beats maintaining a streaming pipeline we
do not yet need.

## Decision

A Search Indexer component rebuilds the Search Index once per hour from a
full catalog snapshot.

- The Search Indexer reads from the Product Catalog DB.
- The Search Indexer writes to the Search Index.
- The Growth team owns the Search Indexer.

This decision affects the Search Indexer component.

## Consequences

Simple and robust, but catalog changes can take up to one hour to appear in
search results. We accept the freshness lag because merchandising updates are
batched and announced.
