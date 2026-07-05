# MySQL Indexing

In MySQL with the InnoDB engine, the primary key is a **clustered** index: the table
rows are physically stored in primary-key order inside the B-tree leaf pages. There
is exactly one clustered index per table, which is why the choice of primary key
affects the layout of everything.

Secondary indexes store the indexed columns plus the primary-key value, not a direct
row pointer. Looking up a row through a secondary index therefore does a second
lookup into the clustered index — a "bookmark lookup" — unless the index is a
covering index that already contains every column the query needs.

Use `EXPLAIN` to confirm which index the optimizer picked and whether it avoided the
extra clustered-index lookup.
