# Binary Search

Binary search finds a target value inside a **sorted** array in logarithmic time.
It keeps two pointers, `low` and `high`, and repeatedly inspects the middle
element. If the middle is smaller than the target the left half is discarded, if
larger the right half is discarded, and the search continues on what remains.

Because the search space halves every step, the running time is `O(log n)`. The
classic off-by-one bugs live in the loop condition (`low <= high`) and in how the
midpoint is computed — `low + (high - low) / 2` avoids integer overflow that
`(low + high) / 2` can hit on large arrays.

A sorted precondition is mandatory: on unsorted input the result is meaningless.
Variants return the first or last matching index, or the insertion point for a
missing value (the "lower bound" / "upper bound" family).
