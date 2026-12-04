# Analytics

Analytics powers internal revenue dashboards, funnel reporting, and cohort queries.

- Owner: Growth team
- Tier: standard

## Overview

Analytics serves aggregated order, search, and conversion metrics to product and finance stakeholders. The Growth team owns Analytics and curates its reporting schemas.

## Dependencies

- Analytics depends on the Event Warehouse Loader component for fresh event ingestion.
- Analytics reads from the Analytics Warehouse datastore.

## Operations

On-call: Growth team, business hours only. Deploys: daily.
SLO: p99 under 1200 ms for dashboard queries and 99.5% monthly availability. Runbook highlights: if dashboard metrics lag behind real-time orders, inspect the Event Warehouse Loader consumer lag first.
