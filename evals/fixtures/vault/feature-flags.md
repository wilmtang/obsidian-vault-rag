# Feature Flags

A feature flag wraps new behavior in a runtime toggle so it can be switched on or off
without shipping a new build. This decouples deploying code from releasing the
capability to people who use the product.

Gradual rollout turns the flag on for a growing slice of the audience — one percent,
then ten, then everyone — while metrics are watched for regressions. Targeting rules
can scope a flag to internal staff, a single account, or a geography. If something
breaks, flipping the flag off is an instant kill switch that needs no rollback.

The cost is complexity: every live flag doubles the code paths under test, so stale
flags should be cleaned up once a rollout finishes.
