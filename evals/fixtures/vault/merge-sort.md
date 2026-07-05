# Merge Sort

Merge sort is a divide-and-conquer sorting algorithm. It splits the array in half,
recursively sorts each half, then **merges** the two sorted halves back together in
linear time.

Unlike quicksort, merge sort guarantees `O(n log n)` in the worst case, and it is
**stable** — equal elements keep their original order. The cost is `O(n)` extra
memory for the temporary buffer used during the merge step, which is why quicksort
is often preferred when memory is tight and the input is in RAM.

Merge sort shines for linked lists and for external sorting of data too large to fit
in memory, where sequential access and predictable passes matter more than in-place
operation.
