# ADR-011: Extract tax calculation from Billing into the Tax Calculator component

- Status: accepted
- Date: 2026-09-18
- Deciders: Finance team

## Context

Regional VAT and sales tax tables were previously embedded inside Billing, forcing a full Billing deploy every time a tax jurisdiction updated its rates. The Finance team needed tax logic isolated from invoice settlement.

## Decision

Tax rate lookup and rounding move into a dedicated Tax Calculator component.

- Billing depends on the Tax Calculator.
- The Tax Calculator reads from the Ledger DB datastore.
- The Finance team owns the Tax Calculator.

This decision affects the Tax Calculator component.

## Consequences

Tax jurisdiction updates ship independently of Billing releases. Billing relies on the Tax Calculator at invoice finalization time, so any rounding or tax-table defect in the component surfaces directly in customer invoices.
