# Memoization

Memoization caches the return value of a pure function keyed by its arguments. The
first evaluation with a given input stores the output; every later evaluation with
that same input returns the cached value instead of recomputing it.

It only holds for pure functions — those whose output depends solely on their
inputs and which cause no side effects. A classic use is the naive recursive
Fibonacci, where caching collapses exponential repeated evaluation into linear time.

The trade-off is memory for speed, and a cache that grows without bound. Bounding it
with a least-recently-used eviction policy keeps the footprint in check.
