# Incident Severity Classification

Standard severity levels used across engineering post-mortems and paging policies.

## SEV-1 Critical

A customer-facing outage, data corruption event, or revenue-blocking failure affecting a critical-tier service. Requires immediate acknowledgement within 5 minutes and a dedicated incident commander.

## SEV-2 High

Significant degradation of a customer-facing workflow or partial failure with an available workaround. Requires acknowledgement within 15 minutes and status updates every 30 minutes.

## SEV-3 Moderate

Internal tooling delay, delayed batch synchronization, or minor non-blocking defect. Handled during business hours with next-day follow-up if discovered overnight.
