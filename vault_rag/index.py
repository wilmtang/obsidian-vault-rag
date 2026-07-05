# Copyright (C) 2026 wilmtang <wilm.tang@outlook.com>
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The indexing pipeline: chunk, embed, and rebuild the search indexes."""

import json
import sqlite3
import sys
from pathlib import Path

from vault_rag.config import EMBED_BATCH, EMBED_DIMS, EMBED_MODEL
from vault_rag.text import (
    chunk_id,
    chunk_metadata,
    encode_tags,
    excluded_dirs,
    extract_tags,
    extract_wikilinks,
    frontmatter_tags,
    is_hidden_or_excluded,
    markdown_chunks,
    sha256,
    split_frontmatter,
)
from vault_rag.db import connect, ensure_vec
from vault_rag.relay import embed_texts, embedding_input


def index(vault: Path, db: Path, force: bool = False) -> tuple[int, int, int]:
    """Refresh chunks and embeddings, touching only changed or missing rows.

    ``force`` ignores stored file hashes and re-chunks every note. Use it after a
    chunking-logic change (fence-aware headings, frontmatter stripping) that does
    not alter file text and so would otherwise be skipped by the hash check.
    """
    con = connect(db)
    seen = set()
    changed = 0
    exclude = excluded_dirs()

    for path in sorted(vault.rglob("*.md")):
        rel_path = path.relative_to(vault)
        # rglob descends into dot-directories; skip .obsidian, .trash, .git, and
        # any RAG_EXCLUDE folder so deleted/config notes never answer questions.
        if is_hidden_or_excluded(rel_path, exclude):
            continue
        rel = rel_path.as_posix()
        seen.add(rel)
        text = path.read_text(encoding="utf-8", errors="replace")
        h = sha256(text)
        # Refresh wikilinks every run. The text is already read for hashing, so this
        # is free and keeps the links table current even for hash-skipped files (so
        # a new links table backfills on the next plain index, no re-embed needed).
        con.execute("DELETE FROM links WHERE src_path = ?", (rel,))
        for target in extract_wikilinks(text):
            con.execute("INSERT INTO links (src_path, target) VALUES (?, ?)", (rel, target))
        old = con.execute("SELECT hash FROM files WHERE path = ?", (rel,)).fetchone()
        if old and old[0] == h and not force:
            continue

        meta = chunk_metadata(rel, text, path.stat().st_mtime)
        # Frontmatter tags are note-level: attach them to every chunk of the file
        # so `--tag` can find notes tagged only in their YAML header.
        fm_tags = frontmatter_tags(split_frontmatter(text.splitlines())[0])
        # Snapshot existing embeddings keyed by the content-hash the chunk *would*
        # get, recomputed from the stored heading+text. Keying by content (not the
        # stored id) means unchanged chunks keep their vector across a re-chunk even
        # during the one-time migration off positional ids; only chunks whose text
        # actually changed fall through to embed_pending_chunks.
        prior_embeddings = {
            chunk_id(rel, row[0] or "", row[1]): row[2]
            for row in con.execute(
                "SELECT heading, text, embedding FROM chunks WHERE path = ? "
                "AND embedding IS NOT NULL AND embedding_model = ?",
                (rel, EMBED_MODEL),
            )
        }
        # Delete and reinsert per file. That is simpler than diffing chunks and
        # cheap for this vault size.
        con.execute("DELETE FROM chunks WHERE path = ?", (rel,))
        inserted_ids: set[str] = set()
        for chunk in markdown_chunks(path, rel):
            # Two byte-identical sections under the same heading hash to one id;
            # keep the first and skip the redundant duplicate.
            if chunk["id"] in inserted_ids:
                continue
            inserted_ids.add(chunk["id"])
            inline = extract_tags("\n".join([chunk["heading"], chunk["text"]]))
            tags = encode_tags(sorted(set(inline) | set(fm_tags)))
            reused = prior_embeddings.get(chunk["id"])
            con.execute(
                """
                INSERT INTO chunks
                  (id, path, heading, start_line, end_line, text,
                   folder, filename, tags, modified_at, embedding, embedding_model)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    chunk["id"],
                    chunk["path"],
                    chunk["heading"],
                    chunk["start_line"],
                    chunk["end_line"],
                    chunk["text"],
                    meta["folder"],
                    meta["filename"],
                    tags,
                    meta["modified_at"],
                    reused,
                    EMBED_MODEL if reused else None,
                ),
            )
        con.execute(
            "INSERT OR REPLACE INTO files (path, hash) VALUES (?, ?)",
            (rel, h),
        )
        changed += 1

    # Keep the DB honest when a note is deleted or renamed.
    old_paths = {r[0] for r in con.execute("SELECT path FROM files")}
    for rel in old_paths - seen:
        con.execute("DELETE FROM chunks WHERE path = ?", (rel,))
        con.execute("DELETE FROM files WHERE path = ?", (rel,))
        con.execute("DELETE FROM links WHERE src_path = ?", (rel,))

    backfill_chunk_metadata(con, vault)
    rebuild_fts(con)
    embedded = embed_pending_chunks(con)
    vec_rows = rebuild_vec_index(con)
    con.commit()
    return changed, embedded, vec_rows


def backfill_chunk_metadata(con: sqlite3.Connection, vault: Path) -> int:
    rows = con.execute(
        """
        SELECT rowid, path, heading, text
        FROM chunks
        WHERE folder IS NULL OR filename IS NULL OR tags IS NULL OR modified_at IS NULL
        """
    ).fetchall()
    for rowid, rel, heading, text in rows:
        path = vault / rel
        mtime = path.stat().st_mtime if path.exists() else 0
        meta = chunk_metadata(rel, text, mtime)
        tags = encode_tags(extract_tags("\n".join([heading or "", text])))
        con.execute(
            """
            UPDATE chunks
            SET folder = ?, filename = ?, tags = ?, modified_at = ?
            WHERE rowid = ?
            """,
            (meta["folder"], meta["filename"], tags, meta["modified_at"], rowid),
        )
    return len(rows)


def rebuild_fts(con: sqlite3.Connection) -> int:
    con.execute("DELETE FROM chunk_fts")
    rows = con.execute("SELECT id, path, heading, text FROM chunks ORDER BY rowid").fetchall()
    for row in rows:
        con.execute(
            "INSERT INTO chunk_fts (id, path, heading, text) VALUES (?, ?, ?, ?)",
            row,
        )
    return len(rows)


def rebuild_vec_index(con: sqlite3.Connection) -> int:
    """Rebuild sqlite-vec from stored chunk embeddings."""
    sqlite_vec = ensure_vec(con)
    rows = con.execute(
        """
        SELECT rowid, embedding
        FROM chunks
        WHERE embedding IS NOT NULL AND embedding_model = ?
        ORDER BY rowid
        """,
        (EMBED_MODEL,),
    ).fetchall()
    total = con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    if total and len(rows) != total:
        raise SystemExit("Missing embeddings. Run `python rag.py index` first.")
    con.execute("DELETE FROM vec_chunks")
    for rowid, embedding in rows:
        vector = json.loads(embedding)
        if len(vector) != EMBED_DIMS:
            raise SystemExit(f"Expected {EMBED_DIMS} dims, got {len(vector)} for rowid {rowid}")
        con.execute(
            "INSERT INTO vec_chunks(rowid, embedding) VALUES (?, ?)",
            (rowid, sqlite_vec.serialize_float32(vector)),
        )
    con.commit()
    return len(rows)


def embed_pending_chunks(con: sqlite3.Connection) -> int:
    """Backfill missing or stale vectors into the local SQLite DB."""
    pending = con.execute(
        """
        SELECT id, path, heading, text
        FROM chunks
        WHERE embedding IS NULL OR embedding_model IS NULL OR embedding_model != ?
        ORDER BY id
        """,
        (EMBED_MODEL,),
    ).fetchall()
    total = len(pending)
    for i in range(0, total, EMBED_BATCH):
        batch = pending[i : i + EMBED_BATCH]
        texts = [embedding_input(row[1], row[2] or "", row[3]) for row in batch]
        vectors = embed_texts(texts)
        for row, vector in zip(batch, vectors):
            con.execute(
                "UPDATE chunks SET embedding = ?, embedding_model = ? WHERE id = ?",
                (json.dumps(vector, separators=(",", ":")), EMBED_MODEL, row[0]),
            )
        con.commit()
        # A first index run is ~120 silent batches over minutes; report progress
        # to stderr so stdout stays parseable and the run does not look hung.
        done = min(i + EMBED_BATCH, total)
        print(f"embedded {done}/{total} chunks", file=sys.stderr)
    return total
