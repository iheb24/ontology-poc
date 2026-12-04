# Deploy Freeze Policy

When we stop shipping and why.

## Freeze Windows

Production deploys freeze during the last two weeks of November and during
any live shopping event with a forecast above 2x baseline traffic. The freeze
lifts when the event retrospective closes.

## Exceptions

Security fixes and incident hotfixes may ship during a freeze with the
incident commander's approval. Everything else waits. "We already tested it"
is not an exception.

## During a Freeze

Teams merge to feature branches and keep main releasable. Canary deploys to
internal-only environments continue; they are explicitly out of freeze scope
because they cannot touch customers.
