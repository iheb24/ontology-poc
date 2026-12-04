# Recommendations

The Recommendations service serves personalized product suggestions.

- Owner: Platform team
- Tier: standard

## Overview

Recommendations computes "customers also viewed" and home-feed suggestions.
The Platform team owns the Recommendations service.

## Dependencies

- The Recommendations service reads from the Product Catalog DB datastore.

## Operations

On-call: Platform team, business hours. The service is read-only and fails
open: when Recommendations is down, the clients render the default catalog
view instead.
