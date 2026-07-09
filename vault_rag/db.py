# Copyright (C) 2026 wilmtang <wilm.tang@outlook.com>
# SPDX-License-Identifier: AGPL-3.0-or-later
"""SQLite schema and the sqlite-vec virtual table."""

import sqlite3
from pathlib import Path

from vault_rag.config import EMBED_DIMS


def connect(db: Path) -> sqlite3.Connection:
    """Open the DB and create the tiny schema if this is the first run."""
    con = sqlite3.connect(db)
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS files (
          path TEXT PRIMARY KEY,
          hash TEXT NOT NULL
        )
        """
    )
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks (
          id TEXT PRIMARY KEY,
          path TEXT NOT NULL,
          heading TEXT,
          start_line INTEGER NOT NULL,
          end_line INTEGER NOT NULL,
          text TEXT NOT NULL,
          folder TEXT,
          filename TEXT,
          tags TEXT,
          modified_at INTEGER,
          embedding TEXT,
          embedding_model TEXT,
          image_path TEXT
        )
        """
    )
    cols = {row[1] for row in con.execute("PRAGMA table_info(chunks)")}
    for name, ddl in {
        "folder": "ALTER TABLE chunks ADD COLUMN folder TEXT",
        "filename": "ALTER TABLE chunks ADD COLUMN filename TEXT",
        "tags": "ALTER TABLE chunks ADD COLUMN tags TEXT",
        "modified_at": "ALTER TABLE chunks ADD COLUMN modified_at INTEGER",
        "embedding": "ALTER TABLE chunks ADD COLUMN embedding TEXT",
        "embedding_model": "ALTER TABLE chunks ADD COLUMN embedding_model TEXT",
        # image_path marks a chunk whose text came from OCR of an embedded image
        # (NULL for ordinary Markdown chunks); it drives the image-aware citation.
        "image_path": "ALTER TABLE chunks ADD COLUMN image_path TEXT",
    }.items():
        if name not in cols:
            con.execute(ddl)
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS queries (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
          question TEXT NOT NULL,
          retrieval_question TEXT,
          limit_n INTEGER NOT NULL,
          candidate_n INTEGER,
          search_mode TEXT,
          chat_model TEXT NOT NULL,
          embed_model TEXT NOT NULL,
          answer TEXT NOT NULL,
          latency_ms INTEGER NOT NULL
        )
        """
    )
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS query_matches (
          query_id INTEGER NOT NULL,
          rank INTEGER NOT NULL,
          chunk_id TEXT NOT NULL,
          path TEXT NOT NULL,
          heading TEXT,
          start_line INTEGER NOT NULL,
          end_line INTEGER NOT NULL,
          distance REAL,
          score REAL,
          source TEXT,
          image_path TEXT,
          PRIMARY KEY (query_id, rank),
          FOREIGN KEY (query_id) REFERENCES queries(id)
        )
        """
    )
    qm_cols = {row[1] for row in con.execute("PRAGMA table_info(query_matches)")}
    if "image_path" not in qm_cols:
        con.execute("ALTER TABLE query_matches ADD COLUMN image_path TEXT")
    con.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(
          id UNINDEXED,
          path,
          heading,
          text
        )
        """
    )
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS links (
          src_path TEXT NOT NULL,
          target TEXT NOT NULL
        )
        """
    )
    con.execute("CREATE INDEX IF NOT EXISTS links_src ON links(src_path)")
    # OCR incremental cache: one row per (note, embedded image). `hash` is the
    # image's byte sha256 so OCR only reruns when the image actually changes;
    # `ocr_text` caches the extracted text so re-chunking a note reuses it. Keyed
    # per note (not per image) so an image embedded in several notes is tracked
    # independently and its OCR chunks attach to each note (data-model A).
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS images (
          note_path TEXT NOT NULL,
          path TEXT NOT NULL,
          hash TEXT NOT NULL,
          ocr_text TEXT,
          PRIMARY KEY (note_path, path)
        )
        """
    )
    # PDF incremental cache, the `images` twin: one row per (note, referenced
    # PDF). `hash` is the PDF's byte sha256 so extraction/OCR reruns only when
    # the file changes; `pages` caches the per-page text as a JSON array of
    # [page, text] pairs so re-chunking a note reuses it without touching poppler.
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS pdfs (
          note_path TEXT NOT NULL,
          path TEXT NOT NULL,
          hash TEXT NOT NULL,
          pages TEXT,
          PRIMARY KEY (note_path, path)
        )
        """
    )
    query_cols = {row[1] for row in con.execute("PRAGMA table_info(queries)")}
    if "candidate_n" not in query_cols:
        con.execute("ALTER TABLE queries ADD COLUMN candidate_n INTEGER")
    if "search_mode" not in query_cols:
        con.execute("ALTER TABLE queries ADD COLUMN search_mode TEXT")
    if "retrieval_question" not in query_cols:
        con.execute("ALTER TABLE queries ADD COLUMN retrieval_question TEXT")
    return con


def ensure_vec(con: sqlite3.Connection):
    """Load sqlite-vec and create the vector table."""
    try:
        import sqlite_vec
    except ImportError:
        raise SystemExit("Missing sqlite-vec. Run `python -m pip install -r requirements.txt`.")
    if not hasattr(con, "load_extension"):
        raise SystemExit(
            "This Python sqlite3 cannot load extensions. Use a venv from a Python "
            "with load_extension support, for example `.venv/bin/python rag.py ...`."
        )
    if hasattr(con, "enable_load_extension"):
        con.enable_load_extension(True)
    sqlite_vec.load(con)
    if hasattr(con, "enable_load_extension"):
        con.enable_load_extension(False)
    con.execute(
        f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(embedding float[{EMBED_DIMS}])"
    )
    return sqlite_vec
