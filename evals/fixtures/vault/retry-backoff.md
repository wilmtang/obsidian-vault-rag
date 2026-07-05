# Exponential Backoff

When a call fails transiently, retrying immediately just adds load. Exponential
backoff waits a doubling delay between attempts — 1s, 2s, 4s, 8s — so a struggling
dependency gets room to recover instead of a thundering herd of instant retries.

Add **jitter**, a small random offset on each delay, so many clients that failed at
the same moment do not all wake and retry in lockstep. Cap the maximum delay and the
total number of attempts so a doomed request eventually gives up.

This pattern pairs naturally with a circuit breaker, which stops sending calls to a
dependency that is clearly down until a probe shows it has healed.
