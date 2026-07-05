# Postgres Indexing

When a query is slow, the first thing to check is whether it can use an index.
`EXPLAIN ANALYZE` shows whether Postgres chose a sequential scan or an index scan.
A sequential scan on a large table is the usual cause of a slow `WHERE` clause.

A B-tree index is the default and covers equality and range predicates on ordered
columns. Composite indexes help when queries filter on several columns together,
but only if the leading column is used. Partial indexes narrow an index to a subset
of rows, and expression indexes cover computed values like `lower(email)`.

Indexes speed up reads but slow down writes and consume disk, so index the columns
you actually filter and join on — not every column.
