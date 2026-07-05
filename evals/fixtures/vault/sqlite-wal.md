# SQLite Write-Ahead Logging

By default SQLite uses a rollback journal. Switching to **WAL** mode with
`PRAGMA journal_mode=WAL` changes how durability and concurrency work. Instead of
writing changes into the main database file and journaling the old pages, WAL
appends new pages to a separate `-wal` file and leaves the original database intact.

The main benefit is that readers no longer block writers: many readers can run
concurrently with a single writer. After a crash, SQLite replays the committed
frames in the WAL to bring the database back to a consistent state — the recovery
step that guarantees no committed transaction is lost.

A checkpoint periodically folds the WAL back into the main database file. WAL
requires the database and its clients to share the filesystem, so it does not work
over some network mounts.
