# SLO Definitions

Shared language for service level objectives.

## Tiers

Critical-tier services carry a 99.9% monthly availability objective and a
latency objective set per service. Standard-tier services carry 99.5%
availability and best-effort latency. Internal tools carry no SLO at all.

## Error Budgets

Each critical service consumes its error budget against the monthly
objective. When more than half the budget is gone by mid-month, feature work
pauses in favor of reliability work until the budget recovers.

## Measuring

Availability is measured at the edge, not at the service: a fast error page
still counts as unavailable. Latency is measured as p99 over five-minute
windows, excluding client-caused timeouts.
