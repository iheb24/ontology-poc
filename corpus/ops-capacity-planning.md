# Capacity Planning Guidelines

Headroom targets and load-testing cadence ahead of seasonal traffic peaks.

## Headroom Targets

Stateless services maintain at least 40% CPU headroom at daily peak so single-zone failures do not trigger cascading autoscaling delays. Stateful databases target under 60% sustained IOPS utilization.

## Peak Readiness

Two weeks prior to major promotional events, teams run replay load tests at 2.5x expected peak throughput and verify queue consumer autoscaling thresholds.

## Cost Guardrails

Over-provisioned clusters are right-sized monthly after reviewing 30-day p95 utilization curves.
