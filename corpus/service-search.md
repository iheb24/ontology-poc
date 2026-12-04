# Search

The Search service answers product search queries.

- Owner: Growth team
- Tier: critical

## Overview

Search powers the storefront search box and category pages. The Growth team
owns the Search service.

## Dependencies

- The Search service reads from the Search Index datastore.

## Operations

On-call: Growth team, 24/7. Search degrades gracefully: when results look
stale or incomplete, category browsing still works and is the documented
fallback for shoppers.
