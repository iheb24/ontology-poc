# Billing

Billing is the customer invoicing and tax settlement service.

- Owner: Finance team
- Tier: critical

## Overview

Billing finalizes customer invoices, calculates regional sales tax, and records immutable financial ledger entries. The Finance team owns Billing and carries its primary pager.

## Dependencies

- Billing depends on the Tax Calculator component for tax rate calculation.
- Billing reads from the Ledger DB datastore.
- Billing writes to the Ledger DB datastore.

## Operations

On-call: Finance team, business hours plus month-end close rotation. Deploys: twice weekly.
SLO: p99 under 350 ms for invoice finalization and 99.9% monthly availability. Runbook highlights: if tax lines fail validation, inspect the Tax Calculator before rolling back Billing.
