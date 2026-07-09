# Copyright (C) 2026 wilmtang <wilm.tang@outlook.com>
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The indexing pipeline: chunk, embed, and rebuild the search indexes."""

import json
import sqlite3
import sys
from pathlib import Path

from vault_rag.config import EMBED_BATCH, EMBED_DIMS, EMBED_MODEL
from vault_rag.text import (
    IMAGE_EXTS,
    PDF_EXTS,
    chunk_id,
    chunk_metadata,
    encode_tags,
    excluded_dirs,
    extract_image_refs,
    extract_pdf_refs,
    extract_tags,
    extract_wikilinks,
    frontmatter_tags,
    is_hidden_or_excluded,
    markdown_chunks,
    sha256,
    sha256_bytes,
    split_frontmatter,
    split_long,
)
from vault_rag.db import connect, ensure_vec
from vault_rag.ocr import make_ocr_fn, ocr_enabled
from vault_rag.pdf import make_pdf_fn, pdf_enabled
from vault_rag.relay import embed_texts, embedding_input


def build_attachment_index(vault: Path, exclude: set[str], exts: tuple[str, ...]) -> dict[str, str]:
    """Map a lowercased attachment filename to its vault-relative path, so an
    Obsidian ``![[name]]``/``[[name]]`` ref (which names a file, not a path) can be
    resolved. First match wins on duplicate names — Obsidian is itself ambiguous
    there."""
    index: dict[str, str] = {}
    for path in vault.rglob("*"):
        if path.suffix.lower() not in exts or not path.is_file():
            continue
        rel = path.relative_to(vault)
        if is_hidden_or_excluded(rel, exclude):
            continue
        index.setdefault(path.name.lower(), rel.as_posix())
    return index


def _safe_rel(vault: Path, rel_posix: str) -> str | None:
    """Resolve ``rel_posix`` under the vault and return its relative path only if it
    stays inside the vault and is an existing file (blocks ``../`` traversal)."""
    try:
        base = vault.resolve()
        full = (vault / rel_posix).resolve()
        full.relative_to(base)
    except (ValueError, OSError):
        return None
    return full.relative_to(base).as_posix() if full.is_file() else None


def resolve_attachment_ref(ref: str, note_rel: str, vault: Path, name_index: dict[str, str]):
    """Resolve one image/PDF ref to a vault-relative path, or None. A ref with a
    path is tried relative to the note's folder then the vault root; a bare filename
    falls back to the vault-wide name index (Obsidian ``![[name]]`` style)."""
    note_dir = Path(note_rel).parent
    for candidate in ((note_dir / ref).as_posix(), ref):
        resolved = _safe_rel(vault, candidate)
        if resolved:
            return resolved
    return name_index.get(Path(ref).name.lower())


def _resolve_note_refs(
    vault: Path, note_rel: str, refs: list[tuple[str, int]], name_index: dict[str, str]
) -> dict[str, tuple[int, str]]:
    """Resolve extracted refs to ``{rel_path: (ref_line, byte_hash)}`` for files
    that exist, in document order, first reference line per file. The byte hash is
    what makes reprocessing incremental — it changes only when the bytes change."""
    resolved: dict[str, tuple[int, str]] = {}
    for ref, line_no in refs:
        rel = resolve_attachment_ref(ref, note_rel, vault, name_index)
        if not rel or rel in resolved:
            continue
        try:
            data = (vault / rel).read_bytes()
        except OSError:
            continue
        resolved[rel] = (line_no, sha256_bytes(data))
    return resolved


def resolve_note_images(
    vault: Path, note_rel: str, text: str, name_index: dict[str, str]
) -> dict[str, tuple[int, str]]:
    """``{image_rel: (embed_line, byte_hash)}`` for a note's embedded images."""
    return _resolve_note_refs(vault, note_rel, extract_image_refs(text), name_index)


def resolve_note_pdfs(
    vault: Path, note_rel: str, text: str, name_index: dict[str, str]
) -> dict[str, tuple[int, str]]:
    """``{pdf_rel: (ref_line, byte_hash)}`` for a note's referenced PDFs."""
    return _resolve_note_refs(vault, note_rel, extract_pdf_refs(text), name_index)


def _note_attachments_dirty(
    con: sqlite3.Connection, table: str, note_rel: str, current: dict[str, tuple[int, str]]
) -> bool:
    recorded = dict(
        con.execute(f"SELECT path, hash FROM {table} WHERE note_path = ?", (note_rel,))
    )
    if set(recorded) != set(current):
        return True
    return any(recorded[path] != h for path, (_line, h) in current.items())


def note_images_dirty(
    con: sqlite3.Connection, note_rel: str, current: dict[str, tuple[int, str]]
) -> bool:
    """True if a note's embedded-image set or any image's bytes differ from what was
    recorded last run — the signal that forces a re-chunk even when the note text
    (and so its file hash) is unchanged."""
    return _note_attachments_dirty(con, "images", note_rel, current)


def note_pdfs_dirty(
    con: sqlite3.Connection, note_rel: str, current: dict[str, tuple[int, str]]
) -> bool:
    """The PDF twin of note_images_dirty, against the ``pdfs`` table."""
    return _note_attachments_dirty(con, "pdfs", note_rel, current)


def image_chunks(note_rel: str, image_rel: str, embed_line: int, ocr_text: str):
    """Yield chunks for one image's OCR text, attached to the note (data-model A):
    heading is the image filename and the citation line is the embed's line."""
    filename = Path(image_rel).name
    for piece, _s, _e in split_long(ocr_text, embed_line):
        yield {
            "id": chunk_id(note_rel, filename, piece),
            "path": note_rel,
            "heading": filename,
            "start_line": embed_line,
            "end_line": embed_line,
            "text": piece,
            "image_path": image_rel,
        }


def insert_chunk(con: sqlite3.Connection, chunk: dict, meta: dict, tags: str, embedding):
    """Insert one chunk row, reusing ``embedding`` (and its model tag) when a prior
    identical-content chunk supplied it, else leaving it NULL for embed backfill."""
    con.execute(
        """
        INSERT INTO chunks
          (id, path, heading, start_line, end_line, text,
           folder, filename, tags, modified_at, embedding, embedding_model, image_path)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
            embedding,
            EMBED_MODEL if embedding else None,
            chunk.get("image_path"),
        ),
    )


def sync_note_images(
    con: sqlite3.Connection,
    vault: Path,
    note_rel: str,
    current: dict[str, tuple[int, str]],
    ocr_fn,
    ocr_cache: dict[str, str],
    meta: dict,
    fm_tags: list[str],
    prior_embeddings: dict[str, str],
    inserted_ids: set[str],
) -> None:
    """(Re)build a note's image records and OCR chunks. OCR runs only for images
    whose bytes are new/changed: unchanged images reuse this note's cached text and
    a shared image is OCR'd once per run. Non-text images (empty OCR) are recorded
    but produce no chunk (OCR_PLAN O3). Assumes the note's chunks were just cleared."""
    tags = encode_tags(sorted(set(fm_tags)))
    prior_ocr = {
        path: (h, text)
        for path, h, text in con.execute(
            "SELECT path, hash, ocr_text FROM images WHERE note_path = ?", (note_rel,)
        )
    }
    con.execute("DELETE FROM images WHERE note_path = ?", (note_rel,))
    for image_rel, (embed_line, image_hash) in current.items():
        cached = prior_ocr.get(image_rel)
        if cached and cached[0] == image_hash and cached[1] is not None:
            ocr_text = cached[1]  # unchanged image: reuse this note's stored text
        elif image_hash in ocr_cache:
            ocr_text = ocr_cache[image_hash]  # same bytes already OCR'd this run
        else:
            ocr_text = ocr_fn(vault / image_rel)
        ocr_cache[image_hash] = ocr_text
        con.execute(
            "INSERT INTO images (note_path, path, hash, ocr_text) VALUES (?, ?, ?, ?)",
            (note_rel, image_rel, image_hash, ocr_text),
        )
        if not ocr_text:
            continue
        for chunk in image_chunks(note_rel, image_rel, embed_line, ocr_text):
            if chunk["id"] in inserted_ids:
                continue
            inserted_ids.add(chunk["id"])
            insert_chunk(con, chunk, meta, tags, prior_embeddings.get(chunk["id"]))


def pdf_chunks(note_rel: str, pdf_rel: str, ref_line: int, page_no: int, page_text: str):
    """Yield chunks for one PDF page's text, attached to the note (data-model A):
    heading is ``file.pdf p.N`` and the citation line is the reference's line in
    the note. ``image_path`` carries the page as an Obsidian-style ``#page=N``
    anchor so the exact page flows through retrieval, logs, and MCP with no new
    schema columns."""
    heading = f"{Path(pdf_rel).name} p.{page_no}"
    for piece, _s, _e in split_long(page_text, ref_line):
        yield {
            "id": chunk_id(note_rel, heading, piece),
            "path": note_rel,
            "heading": heading,
            "start_line": ref_line,
            "end_line": ref_line,
            "text": piece,
            "image_path": f"{pdf_rel}#page={page_no}",
        }


def sync_note_pdfs(
    con: sqlite3.Connection,
    vault: Path,
    note_rel: str,
    current: dict[str, tuple[int, str]],
    pdf_fn,
    pdf_cache: dict[str, list],
    meta: dict,
    fm_tags: list[str],
    prior_embeddings: dict[str, str],
    inserted_ids: set[str],
) -> None:
    """(Re)build a note's PDF records and page chunks — the PDF twin of
    sync_note_images. Extraction runs only for PDFs whose bytes are new/changed:
    unchanged PDFs reuse this note's cached per-page text and a PDF referenced by
    several notes is processed once per run. A PDF with no useful text is recorded
    but produces no chunk. Assumes the note's chunks were just cleared."""
    tags = encode_tags(sorted(set(fm_tags)))
    prior = {
        path: (h, pages)
        for path, h, pages in con.execute(
            "SELECT path, hash, pages FROM pdfs WHERE note_path = ?", (note_rel,)
        )
    }
    con.execute("DELETE FROM pdfs WHERE note_path = ?", (note_rel,))
    for pdf_rel, (ref_line, pdf_hash) in current.items():
        cached = prior.get(pdf_rel)
        if cached and cached[0] == pdf_hash and cached[1] is not None:
            pages = json.loads(cached[1])  # unchanged PDF: reuse stored page text
        elif pdf_hash in pdf_cache:
            pages = pdf_cache[pdf_hash]  # same bytes already processed this run
        else:
            pages = pdf_fn(vault / pdf_rel)
        pdf_cache[pdf_hash] = pages
        con.execute(
            "INSERT INTO pdfs (note_path, path, hash, pages) VALUES (?, ?, ?, ?)",
            (note_rel, pdf_rel, pdf_hash, json.dumps(pages, separators=(",", ":"))),
        )
        for page_no, page_text in pages:
            for chunk in pdf_chunks(note_rel, pdf_rel, ref_line, page_no, page_text):
                if chunk["id"] in inserted_ids:
                    continue
                inserted_ids.add(chunk["id"])
                insert_chunk(con, chunk, meta, tags, prior_embeddings.get(chunk["id"]))


def index(vault: Path, db: Path, force: bool = False, ocr_fn=None, pdf_fn=None) -> tuple[int, int, int]:
    """Refresh chunks and embeddings, touching only changed or missing rows.

    ``force`` ignores stored file hashes and re-chunks every note. Use it after a
    chunking-logic change (fence-aware headings, frontmatter stripping) that does
    not alter file text and so would otherwise be skipped by the hash check.

    ``ocr_fn`` is a ``callable(Path) -> str`` used to OCR embedded images; when it
    is None the engine is resolved from ``RAG_OCR``/``RAG_OCR_ENGINE`` (off by
    default). Passing a function in (as the selftest does with a stub) turns OCR on
    without needing a real engine or the relay.

    ``pdf_fn`` is a ``callable(Path) -> [(page, text)]`` for referenced PDFs; when
    it is None it is resolved from ``RAG_OCR_PDF`` (off by default, and only when
    OCR itself is on). A stub turns PDF indexing on without poppler.
    """
    con = connect(db)
    seen = set()
    changed = 0
    exclude = excluded_dirs()
    # OCR is opt-in. Resolve the engine once per run (tests inject a stub ocr_fn).
    # When OCR is off, ocr_fn stays None and the image path below is skipped whole.
    if ocr_fn is None and ocr_enabled():
        ocr_fn = make_ocr_fn()
    # PDFs are a second opt-in on top of OCR (RAG_OCR_PDF): scanned pages need the
    # OCR engine, and poppler is an extra system dependency image users may lack.
    if pdf_fn is None and ocr_fn is not None and pdf_enabled():
        pdf_fn = make_pdf_fn(ocr_fn)
    exts = IMAGE_EXTS + (PDF_EXTS if pdf_fn is not None else ())
    name_index = build_attachment_index(vault, exclude, exts) if ocr_fn is not None else {}
    ocr_cache: dict[str, str] = {}  # image byte-hash -> text, dedup across notes this run
    pdf_cache: dict[str, list] = {}  # pdf byte-hash -> pages, dedup across notes this run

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
        # Resolve embedded images and referenced PDFs before the hash-skip: either
        # can change while its note does not, so a dirty attachment must still
        # force the note to re-chunk (its chunks live under the note and were
        # deleted with it last time).
        current_images = (
            resolve_note_images(vault, rel, text, name_index) if ocr_fn is not None else {}
        )
        current_pdfs = (
            resolve_note_pdfs(vault, rel, text, name_index) if pdf_fn is not None else {}
        )
        # Dirty also covers a recorded attachment now missing/removed, so its stale
        # chunks get cleaned up even when the note text itself did not change.
        images_dirty = ocr_fn is not None and note_images_dirty(con, rel, current_images)
        pdfs_dirty = pdf_fn is not None and note_pdfs_dirty(con, rel, current_pdfs)
        if old and old[0] == h and not force and not images_dirty and not pdfs_dirty:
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
        # cheap for this vault size. This clears the note's image chunks too, so
        # sync_note_images below rebuilds them (reusing embeddings via the snapshot).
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
            insert_chunk(con, chunk, meta, tags, prior_embeddings.get(chunk["id"]))
        if ocr_fn is not None:
            sync_note_images(
                con, vault, rel, current_images, ocr_fn, ocr_cache,
                meta, fm_tags, prior_embeddings, inserted_ids,
            )
        if pdf_fn is not None:
            sync_note_pdfs(
                con, vault, rel, current_pdfs, pdf_fn, pdf_cache,
                meta, fm_tags, prior_embeddings, inserted_ids,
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
        con.execute("DELETE FROM images WHERE note_path = ?", (rel,))
        con.execute("DELETE FROM pdfs WHERE note_path = ?", (rel,))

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
