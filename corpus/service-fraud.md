# Fraud

Fraud evaluates order risk signals and blocks high-risk payment attempts.

- Owner: Trust team
- Tier: critical

## Overview

Fraud scores incoming checkout sessions against velocity counters and merchant risk rules. The Trust team owns Fraud and maintains its rule engine.

## Dependencies

- Fraud depends on the Fraud Scorer component for real-time risk evaluation.
- Fraud reads from the Risk Rules DB datastore.

## Operations

On-call: Trust team, 24/7 rotation. Deploys: three times weekly.
SLO: p99 under 180 ms for risk evaluation and 99.9% monthly availability. Runbook highlights: if evaluation latency spikes, switch the Fraud Scorer into shadow mode via the feature flag before bypassing checks.
