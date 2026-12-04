# INC-009: Duplicate invoice tax lines from rounding retry loop

- Date: 2026-11-12
- Severity: SEV-1
- Duration: 52 minutes

## Summary

Roughly 190 settled customer invoices received duplicate regional tax entries during a midnight VAT rate reload, triggering reconciliation alerts in month-end accounting.

## Root Cause

INC-009 was caused by the Tax Calculator component. A non-idempotent retry inside the Tax Calculator emitted a second tax calculation row whenever an invoice request overlapped a rate-table reload.

## Impact

INC-009 affects the Billing service, which wrote duplicate tax rows to customer invoices and required manual credit-note adjustments by the Finance team.

## Mitigation

The Finance team patched the Tax Calculator to key tax calculations by invoice ID and issued compensating credit notes in Ledger DB.
