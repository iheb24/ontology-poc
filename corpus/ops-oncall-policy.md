# On-Call Policy

How rotations and escalations work across all teams.

## Rotations

Primary rotations run weekly, Tuesday to Tuesday, with a secondary shadow for
every critical tier. Handovers happen at 10:00 local with a written note in
the handover channel; verbal handovers alone do not count.

## Response Targets

SEV-1 pages require acknowledgement within 5 minutes and a status note every
15 minutes. SEV-2 acknowledges within 15 minutes. SEV-3 enters the next
business day's triage queue. Anything below that is a ticket, not a page.

## Escalation

If the primary does not acknowledge in time, the paging tool escalates to the
secondary, then to the team lead, then to the engineering manager on duty.
Escalation is never a punishment; slow acknowledgement is a tooling signal.
