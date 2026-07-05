# Quicksort

Quicksort is a divide-and-conquer sorting algorithm. It picks a **pivot** element,
partitions the array so that everything smaller sits to the left and everything
larger to the right, then recurses into each partition.

Average-case time complexity is `O(n log n)`, but a bad pivot on already-sorted
input degrades it to `O(n^2)`. Randomized or median-of-three pivot selection makes
the worst case unlikely in practice. Quicksort sorts in place and is not stable.

Contrast with merge sort, which guarantees `O(n log n)` but needs `O(n)` extra
space. Quicksort's cache-friendly partitioning usually makes it faster in practice
despite the worse theoretical bound.
