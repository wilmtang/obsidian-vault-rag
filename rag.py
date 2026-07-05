#!/usr/bin/env python3
import argparse
import datetime
import hashlib
import json
import math
import os
import re
import ssl
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path


# ---- Configuration ---------------------------------------------------------
# Everything configurable is read from the environment, with a repo-local `.env`
# as the fallback source (see `.env.example`). That keeps the tool portable:
# another user points `RAG_VAULT` at their own vault and the `RAG_*_BASE_URL` /
# `*_API_KEY` variables at their own provider without touching code. Repo-local
# paths resolve next to this file (not the working directory) so scheduled jobs
# and MCP clients work regardless of where they are launched.
DEFAULT_ENV = Path(__file__).with_name(".env")


def load_env(path: Path = DEFAULT_ENV):
    """Load simple ``KEY=value`` lines from a local ``.env`` without overwriting
    anything already exported — an exported variable always wins over the file."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if not key or key in os.environ:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ[key] = value


# Load `.env` before reading any config below, so the vault path, model names, and
# tuning knobs can all come from the file rather than only from exported variables.
load_env()

# Vault to index. Override with RAG_VAULT; the iCloud path is only a convenience
# default for macOS Obsidian users and is expected to be overridden elsewhere.
DEFAULT_VAULT = Path(
    os.environ.get("RAG_VAULT")
    or "~/Library/Mobile Documents/iCloud~md~obsidian/Documents/iCloud Vault"
).expanduser()
# SQLite database holding chunks, embeddings, query logs, and links (RAG_DB).
DEFAULT_DB = Path(
    os.environ.get("RAG_DB") or Path(__file__).with_name("vault-rag.sqlite3")
).expanduser()
# Retrieval eval set (RAG_EVALS).
DEFAULT_EVALS = Path(
    os.environ.get("RAG_EVALS") or Path(__file__).with_name("evals") / "questions.jsonl"
).expanduser()

CHAT_MODEL = os.environ.get("RAG_CHAT_MODEL", "gemini-flash-3.5-high")
EMBED_MODEL = os.environ.get("RAG_EMBED_MODEL", "text-multilingual-embedding-002")
EMBED_BATCH = int(os.environ.get("RAG_EMBED_BATCH", "16"))
EMBED_DIMS = int(os.environ.get("RAG_EMBED_DIMS", "768"))
MAX_CHARS = int(os.environ.get("RAG_CHUNK_CHARS", "3200"))
OVERLAP = int(os.environ.get("RAG_CHUNK_OVERLAP", "300"))
DEFAULT_CANDIDATES = int(os.environ.get("RAG_CANDIDATES", "30"))

# Endpoint resolution. One OpenAI-compatible endpoint can serve both embeddings
# and chat (set RAG_BASE_URL + one of the key variables), or the two can point at
# different providers via RAG_EMBED_BASE_URL / RAG_CHAT_BASE_URL and matching
# RAG_EMBED_API_KEY / RAG_CHAT_API_KEY. The service-specific variable wins; the
# shared one is the fallback.
SHARED_URL_VARS = ("RAG_BASE_URL", "OPENAI_BASE_URL", "PROXY_URL")
SHARED_KEY_VARS = ("RAG_API_KEY", "LITELLM_MASTER_KEY", "OPENAI_API_KEY", "API_KEY")


def _first_env(env: dict, names) -> str | None:
    for name in names:
        if env.get(name):
            return env[name]
    return None


def resolve_endpoint(env: dict, url_vars, key_vars, what: str) -> tuple[str, str]:
    """Resolve a base URL and API key for one service from ``env``, trying the
    service-specific variable first and the shared one second."""
    url = _first_env(env, url_vars)
    key = _first_env(env, key_vars)
    if not url or not key:
        raise SystemExit(
            f"Missing {what} config. Set {url_vars[0]} and {key_vars[0]} "
            "(or a shared RAG_BASE_URL / RAG_API_KEY) in .env or the environment."
        )
    return url.rstrip("/"), key


def embed_config() -> tuple[str, str]:
    """Base URL and key for the embeddings endpoint."""
    return resolve_endpoint(
        os.environ, ("RAG_EMBED_BASE_URL",) + SHARED_URL_VARS,
        ("RAG_EMBED_API_KEY",) + SHARED_KEY_VARS, "embedding",
    )


def chat_config() -> tuple[str, str]:
    """Base URL and key for the chat-completions endpoint."""
    return resolve_endpoint(
        os.environ, ("RAG_CHAT_BASE_URL",) + SHARED_URL_VARS,
        ("RAG_CHAT_API_KEY",) + SHARED_KEY_VARS, "chat",
    )
STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "did",
    "do",
    "for",
    "how",
    "i",
    "is",
    "my",
    "of",
    "on",
    "or",
    "the",
    "to",
    "what",
}


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def chunk_id(path: str, heading: str, text: str) -> str:
    """Content-addressed chunk id. Because it hashes only path + heading + text, a
    chunk keeps its id when unrelated parts of the note change, so query_matches
    and eval ``expected_chunk_ids`` stay meaningful and a forced reindex can reuse
    the stored embedding for any chunk whose text did not change."""
    return sha256("\n".join([path, heading or "", text]))[:16]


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
          embedding_model TEXT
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
          PRIMARY KEY (query_id, rank),
          FOREIGN KEY (query_id) REFERENCES queries(id)
        )
        """
    )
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
    query_cols = {row[1] for row in con.execute("PRAGMA table_info(queries)")}
    if "candidate_n" not in query_cols:
        con.execute("ALTER TABLE queries ADD COLUMN candidate_n INTEGER")
    if "search_mode" not in query_cols:
        con.execute("ALTER TABLE queries ADD COLUMN search_mode TEXT")
    if "retrieval_question" not in query_cols:
        con.execute("ALTER TABLE queries ADD COLUMN retrieval_question TEXT")
    return con


def split_long(text: str, start_line: int):
    """Split one heading section without losing too much boundary context."""
    while len(text) > MAX_CHARS:
        cut = text.rfind("\n", 0, MAX_CHARS)
        if cut < MAX_CHARS // 2:
            cut = MAX_CHARS
        piece = text[:cut].strip()
        end_line = start_line + piece.count("\n")
        if piece:
            yield piece, start_line, end_line
        text = text[max(0, cut - OVERLAP) :].lstrip()
        start_line = max(start_line, end_line - OVERLAP // 80)
    if text.strip():
        yield text.strip(), start_line, start_line + text.count("\n")


def fence_token(line: str) -> str | None:
    """Return the fence marker (```` ``` ```` or ``~~~``) if this line opens or closes
    a fenced code block, else None. Info strings after the marker are ignored."""
    stripped = line.strip()
    if stripped.startswith("```"):
        return "```"
    if stripped.startswith("~~~"):
        return "~~~"
    return None


def is_heading(line: str) -> bool:
    """A real ATX heading: 1-6 leading ``#`` then whitespace. Excludes ``#include``,
    ``#define``, ``#fff``, and bare ``#`` — none of which are Markdown headings."""
    return re.match(r"^#{1,6}\s", line) is not None


def strip_code_fences(text: str) -> str:
    """Drop fenced code blocks so their ``#`` lines are not mistaken for headings or
    Obsidian tags. State toggles on lines whose stripped text opens/closes a fence."""
    out = []
    in_fence = False
    fence_marker = ""
    for line in text.splitlines():
        token = fence_token(line)
        if in_fence:
            if token == fence_marker:
                in_fence = False
                fence_marker = ""
            continue
        if token:
            in_fence = True
            fence_marker = token
            continue
        out.append(line)
    return "\n".join(out)


def split_frontmatter(lines: list[str]) -> tuple[list[str], int]:
    """If the note opens with a YAML ``---`` block, return its inner lines and the
    1-based line number where the body begins (so citations still point at real
    file lines). No/unterminated frontmatter returns ``([], 1)``."""
    if not lines or lines[0].strip() != "---":
        return [], 1
    for i in range(1, len(lines)):
        if lines[i].strip() in ("---", "..."):
            return lines[1:i], i + 2
    return [], 1


def clean_tag(raw: str) -> str:
    """Normalize one frontmatter tag value: drop quotes, a leading ``#``, spaces."""
    return raw.strip().strip("\"'").lstrip("#").strip()


def frontmatter_tags(fm_lines: list[str]) -> list[str]:
    """Parse ``tags:`` from a YAML frontmatter block, stdlib only. Supports a flow
    list (``tags: [a, b]``), a block list (``tags:`` then indented ``- a`` lines),
    and a bare scalar (``tags: a``). Other keys' block lists are ignored."""
    tags: list[str] = []
    i = 0
    while i < len(fm_lines):
        stripped = fm_lines[i].strip()
        if stripped.startswith("tags:"):
            rest = stripped[len("tags:"):].strip()
            if rest.startswith("["):
                tags.extend(clean_tag(t) for t in rest.strip("[]").split(","))
            elif rest:
                tags.append(clean_tag(rest))
            else:
                j = i + 1
                while j < len(fm_lines) and fm_lines[j].strip().startswith("- "):
                    tags.append(clean_tag(fm_lines[j].strip()[2:]))
                    j += 1
                i = j - 1
        i += 1
    return sorted({t for t in tags if t})


def strip_frontmatter(text: str) -> str:
    """Return the note text with a leading YAML frontmatter block removed."""
    lines = text.splitlines()
    _, body_start = split_frontmatter(lines)
    return "\n".join(lines[body_start - 1:]) if body_start > 1 else text


def markdown_chunks(path: Path, rel: str):
    """Yield chunks with source metadata suitable for citation."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    # Drop a leading YAML frontmatter block so it does not pollute the first
    # chunk's text (and embedding); citations still use real file line numbers.
    _, body_start = split_frontmatter(lines)
    heading = ""
    buf = []
    start = body_start
    in_fence = False
    fence_marker = ""

    def flush(end_line: int):
        nonlocal buf, start
        text = "\n".join(buf).strip()
        if not text:
            buf = []
            return
        for piece, s, e in split_long(text, start):
            yield {
                "id": chunk_id(rel, heading, piece),
                "path": rel,
                "heading": heading,
                "start_line": s,
                "end_line": e,
                "text": piece,
            }
        buf = []
        start = end_line + 1

    for line_no, line in enumerate(lines[body_start - 1:], body_start):
        token = fence_token(line)
        if in_fence:
            if token == fence_marker:
                in_fence = False
                fence_marker = ""
            buf.append(line)
            continue
        if token:
            in_fence = True
            fence_marker = token
            buf.append(line)
            continue
        # Only real headings outside code fences start a new chunk. A shell
        # comment or ``#include`` inside a fence must not split the section.
        if is_heading(line) and buf:
            yield from flush(line_no - 1)
        if is_heading(line):
            heading = line.lstrip("#").strip()
            start = line_no
        buf.append(line)

    if buf:
        yield from flush(len(lines))


def excluded_dirs() -> set[str]:
    """Folder names to skip when indexing, from RAG_EXCLUDE (comma-separated)."""
    return {d.strip() for d in os.environ.get("RAG_EXCLUDE", "").split(",") if d.strip()}


def is_hidden_or_excluded(rel: Path, exclude: set[str]) -> bool:
    """True if any path component is a dot-directory (``.obsidian``, ``.trash``,
    ``.git``) or an explicitly excluded folder name."""
    return any(part.startswith(".") or part in exclude for part in rel.parts)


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


def search(
    db: Path,
    question: str,
    limit: int = 6,
    filters: dict | None = None,
    mode: str = "hybrid",
    candidates: int = DEFAULT_CANDIDATES,
):
    """Return the top sqlite-vec matches for a question."""
    con = connect(db)
    return search_con(con, question, limit, filters, mode, candidates)


def search_con(
    con: sqlite3.Connection,
    question: str,
    limit: int = 6,
    filters: dict | None = None,
    mode: str = "hybrid",
    candidates: int = DEFAULT_CANDIDATES,
):
    """Return retrieval matches using an existing connection."""
    qvec = embed_texts([question])[0]
    candidate_limit = max(limit, candidates)
    if mode == "vector":
        matches = vec_search(con, qvec, candidate_limit, filters)
    elif mode == "keyword":
        matches = fts_search(con, question, candidate_limit, filters)
    elif mode == "hybrid":
        matches = hybrid_search(con, question, qvec, candidate_limit, filters)
    else:
        raise SystemExit(f"Unknown search mode: {mode}")
    # Neighbor boost: chunks linked from the top first-stage matches get a small
    # rerank bump and a `link` provenance tag.
    matches = apply_link_boost(con, matches)
    return rerank_matches(question, matches, limit)


def hybrid_search(
    con: sqlite3.Connection,
    question: str,
    qvec: list[float],
    candidate_limit: int,
    filters: dict | None = None,
):
    vector = vec_search(con, qvec, candidate_limit, filters)
    keyword = fts_search(con, question, candidate_limit, filters)
    return merge_matches(vector, keyword, candidate_limit)


def vec_search(
    con: sqlite3.Connection,
    qvec: list[float],
    limit: int = 6,
    filters: dict | None = None,
):
    """Query the sqlite-vec virtual table and join back to chunk metadata."""
    sqlite_vec = ensure_vec(con)
    total = con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    vec_total = con.execute("SELECT COUNT(*) FROM vec_chunks").fetchone()[0]
    if total and vec_total != total:
        raise SystemExit("sqlite-vec index is stale. Run `python rag.py index` first.")
    # ponytail: filtered searches overfetch then trim; pushdown can wait until
    # this vault is large enough for filtered recall to be a measured problem.
    candidate_limit = total if has_filters(filters) and total else limit
    rows = con.execute(
        """
        SELECT c.id, c.path, c.heading, c.start_line, c.end_line, c.text,
               c.folder, c.filename, c.tags, c.modified_at, v.distance
        FROM vec_chunks v
        JOIN chunks c ON c.rowid = v.rowid
        WHERE v.embedding MATCH ? AND k = ?
        ORDER BY v.distance
        """,
        (sqlite_vec.serialize_float32(qvec), candidate_limit),
    ).fetchall()
    matches = [
        {
            "id": row[0],
            "path": row[1],
            "heading": row[2] or "",
            "start_line": row[3],
            "end_line": row[4],
            "text": row[5],
            "folder": row[6] or "",
            "filename": row[7] or "",
            "tags": decode_tags(row[8]),
            "modified_at": row[9],
            "distance": row[10],
            "source": "vector",
        }
        for row in rows
    ]
    if has_filters(filters):
        matches = [match for match in matches if metadata_matches(match, filters)]
    return matches[:limit]


def has_filters(filters: dict | None) -> bool:
    return bool(filters and any(filters.values()))


def no_match_message(con: sqlite3.Connection, filters: dict | None) -> str:
    """Explain why retrieval returned nothing. An empty index and filters that
    excluded every chunk are different problems with different fixes; the old
    single "run index first" message was misleading in the filter case."""
    total = con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    if not total:
        return "No local chunks yet. Run `python rag.py index` first."
    if has_filters(filters):
        return (
            "No chunks matched your filters (--path / --folder / --tag). "
            "Loosen or remove them."
        )
    return "No chunks matched this question."


def like(value: str, pattern: str) -> bool:
    # SQL LIKE (which the README references) is case-insensitive, so `--path
    # "algorithm%"` must still match `Algorithms.md`.
    regex = []
    for char in pattern:
        if char == "%":
            regex.append(".*")
        elif char == "_":
            regex.append(".")
        else:
            regex.append(re.escape(char))
    return re.fullmatch("".join(regex), value, re.IGNORECASE) is not None


def parse_since(value: str) -> int:
    """Convert a --since value to a unix timestamp: a relative age (``30d``,
    ``2w``, ``12h``) or an ISO date (``2026-01-31``)."""
    text = value.strip().lower()
    rel = re.fullmatch(r"(\d+)([hdw])", text)
    if rel:
        unit = {"h": 3600, "d": 86400, "w": 604800}[rel.group(2)]
        return int(time.time()) - int(rel.group(1)) * unit
    try:
        return int(datetime.datetime.strptime(text, "%Y-%m-%d").timestamp())
    except ValueError:
        raise SystemExit(
            f"Invalid --since value: {value!r}. Use e.g. 30d, 2w, 12h, or 2026-01-31."
        )


def metadata_matches(match: dict, filters: dict | None) -> bool:
    if not filters:
        return True
    if filters.get("path") and not like(match["path"], filters["path"]):
        return False
    if filters.get("folder") and match["folder"] != filters["folder"].rstrip("/"):
        return False
    if filters.get("since") and (match.get("modified_at") or 0) < filters["since"]:
        return False
    wanted_tags = {tag.lstrip("#") for tag in filters.get("tags", [])}
    return not wanted_tags or bool(wanted_tags & set(match["tags"]))


def extract_tags(text: str) -> list[str]:
    # Strip fenced code first so ``#include`` / ``#define`` / CSS ``#fff`` inside
    # code blocks are not harvested as Obsidian tags.
    cleaned = strip_code_fences(text)
    return sorted(set(re.findall(r"(?<![\w`])#([A-Za-z][A-Za-z0-9_/-]*)", cleaned)))


def extract_wikilinks(text: str) -> list[str]:
    """Extract Obsidian ``[[Target]]`` / ``[[Target|alias]]`` / ``[[Target#heading]]``
    link targets. Code fences are stripped first, and array-literal false positives
    (``[[1,3]]``, ``[[r0, c0]]``) are dropped by requiring a letter and no comma."""
    cleaned = strip_code_fences(text)
    targets = []
    for raw in re.findall(r"\[\[([^\]]+)\]\]", cleaned):
        target = raw.split("|", 1)[0].split("#", 1)[0].strip()
        if target and "," not in target and re.search(r"[A-Za-z]", target):
            targets.append(target)
    return sorted(set(targets))


def encode_tags(tags: list[str]) -> str:
    return json.dumps(tags, separators=(",", ":"))


def decode_tags(raw: str | None) -> list[str]:
    return json.loads(raw) if raw else []


def chunk_metadata(rel: str, text: str, mtime: float) -> dict:
    folder, _, filename = rel.rpartition("/")
    fm_lines, _ = split_frontmatter(text.splitlines())
    tags = sorted(set(extract_tags(strip_frontmatter(text))) | set(frontmatter_tags(fm_lines)))
    return {
        "folder": folder,
        "filename": filename or rel,
        "tags": encode_tags(tags),
        "modified_at": int(mtime),
    }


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


def keyword_terms(text: str) -> list[str]:
    return [
        term.lower()
        for term in re.findall(r"[A-Za-z0-9_/-]+", text)
        if len(term) > 1 and term.lower() not in STOP_WORDS
    ]


def fts_query(text: str) -> str:
    terms = keyword_terms(text)
    return " OR ".join(f'"{term}"' for term in terms)


def fts_search(
    con: sqlite3.Connection,
    question: str,
    limit: int,
    filters: dict | None = None,
):
    query = fts_query(question)
    if not query:
        return []
    total = con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    candidate_limit = total if has_filters(filters) and total else limit
    rows = con.execute(
        """
        WITH hits AS (
          SELECT id, bm25(chunk_fts) AS bm25_score
          FROM chunk_fts
          WHERE chunk_fts MATCH ?
          ORDER BY bm25_score
          LIMIT ?
        )
        SELECT c.id, c.path, c.heading, c.start_line, c.end_line, c.text,
               c.folder, c.filename, c.tags, c.modified_at, hits.bm25_score
        FROM hits
        JOIN chunks c ON c.id = hits.id
        ORDER BY hits.bm25_score
        """,
        (query, candidate_limit),
    ).fetchall()
    matches = [
        {
            "id": row[0],
            "path": row[1],
            "heading": row[2] or "",
            "start_line": row[3],
            "end_line": row[4],
            "text": row[5],
            "folder": row[6] or "",
            "filename": row[7] or "",
            "tags": decode_tags(row[8]),
            "modified_at": row[9],
            "score": row[10],
            "source": "keyword",
        }
        for row in rows
    ]
    if has_filters(filters):
        matches = [match for match in matches if metadata_matches(match, filters)]
    return matches[:limit]


def merge_matches(vector: list[dict], keyword: list[dict], limit: int) -> list[dict]:
    merged: dict[str, dict] = {}
    for source, matches in (("vector", vector), ("keyword", keyword)):
        for rank, match in enumerate(matches, 1):
            existing = merged.setdefault(match["id"], {**match, "score": 0.0, "source": source})
            existing["score"] += 1 / (60 + rank)
            if source not in existing["source"]:
                existing["source"] += f"+{source}"
            if source == "vector":
                existing["distance"] = match.get("distance")
    return sorted(merged.values(), key=lambda match: match["score"], reverse=True)[:limit]


# Weight of the (normalized) first-stage signal relative to lexical overlap in the
# reranker. The old code used a raw 1/(60+rank) first-stage term (~0.016 max) while
# overlap ran 0-1, a ~60x imbalance that turned reranking into a pure lexical sort
# and buried semantic-only matches. 1.5 balances the two (first-stage 0-1.5 vs
# overlap 0-~1.35) and holds/improves the P2-1 eval MRR; overlap still rescues a
# strong exact match from a middling first-stage rank.
RERANK_FS_WEIGHT = float(os.environ.get("RAG_RERANK_FS_WEIGHT", "1.5"))
# Recency tiebreak: a deliberately tiny weight so a newer note edges out an older
# one only when relevance is otherwise a wash — it must not fight relevance. 0.02
# is the largest value that holds the P2-1 eval MRR across all modes; 0.03+ starts
# reshuffling relevant vector matches.
RERANK_RECENCY_WEIGHT = float(os.environ.get("RAG_RERANK_RECENCY_WEIGHT", "0.02"))
# Neighbor boost: how many top first-stage matches seed the wikilink expansion,
# and the rerank bonus for a pool chunk linked from one of those seeds.
LINK_SEED = int(os.environ.get("RAG_LINK_SEED", "5"))
LINK_BOOST = float(os.environ.get("RAG_LINK_BOOST", "0.15"))


def resolve_links(con: sqlite3.Connection, seed_paths: list[str]) -> set[str]:
    """Resolve the wikilink targets of the seed notes to indexed note paths,
    Obsidian-style by filename stem. Self-links are excluded — a neighbor boost is
    for *other* notes a strong match points at."""
    seeds = list(dict.fromkeys(seed_paths))
    if not seeds:
        return set()
    placeholders = ",".join("?" * len(seeds))
    rows = con.execute(
        f"SELECT DISTINCT src_path, target FROM links WHERE src_path IN ({placeholders})", seeds
    ).fetchall()
    if not rows:
        return set()
    stem_to_path: dict[str, str] = {}
    for path, filename in con.execute("SELECT DISTINCT path, filename FROM chunks"):
        stem = (filename or path).rsplit(".md", 1)[0].lower()
        stem_to_path.setdefault(stem, path)
    resolved = set()
    for src_path, target in rows:
        path = stem_to_path.get(target.rsplit("/", 1)[-1].lower())
        if path and path != src_path:  # skip a note linking to itself, not links to other seeds
            resolved.add(path)
    return resolved


def apply_link_boost(con: sqlite3.Connection, matches: list[dict], seed: int = LINK_SEED) -> list[dict]:
    """Tag pool chunks that belong to a note linked from one of the top ``seed``
    first-stage matches, so the reranker can give them a small neighbor boost and
    the ``source`` recorded in ``query_matches`` shows the link provenance."""
    if not matches:
        return matches
    linked = resolve_links(con, [m["path"] for m in matches[:seed]])
    for match in matches:
        if match["path"] in linked and "link" not in match.get("source", ""):
            match["source"] = f"{match.get('source', '')}+link"
    return matches


def minmax_norm(values: list[float]) -> list[float]:
    """Scale to [0, 1]; all-equal inputs map to 0.0 (the signal adds nothing)."""
    lo, hi = min(values), max(values)
    span = hi - lo
    return [(v - lo) / span for v in values] if span else [0.0 for _ in values]


def rerank_matches(question: str, matches: list[dict], limit: int) -> list[dict]:
    terms = set(keyword_terms(question))
    if not terms or not matches:
        return matches[:limit]
    # First-stage signal: the reciprocal rank of the already best-first candidate
    # order, min-max normalized so it is comparable in scale to lexical overlap
    # instead of being ~60x smaller.
    fs_norm = minmax_norm([1 / (60 + rank) for rank in range(1, len(matches) + 1)])
    recency_norm = minmax_norm([match.get("modified_at") or 0 for match in matches])
    reranked = []
    for i, match in enumerate(matches):
        # Word-boundary matching (whole tokens, not substrings) so "search" no
        # longer matches "research".
        hay_words = set(
            keyword_terms(
                " ".join([match.get("path", ""), match.get("heading", ""), match.get("text", "")])
            )
        )
        title_words = set(
            keyword_terms(" ".join([match.get("path", ""), match.get("heading", "")]))
        )
        overlap = len(terms & hay_words) / len(terms)
        title_overlap = len(terms & title_words) / len(terms)
        source = match.get("source", "")
        # "+" marks agreement between vector and keyword; guard against the "+link"
        # tag counting as retrieval-source agreement on its own.
        source_agreement = 0.1 if "+" in source.replace("+link", "") else 0.0
        link_boost = LINK_BOOST if "link" in source else 0.0
        match = {**match, "first_stage_score": match.get("score")}
        match["score"] = (
            RERANK_FS_WEIGHT * fs_norm[i]
            + overlap
            + 0.25 * title_overlap
            + source_agreement
            + RERANK_RECENCY_WEIGHT * recency_norm[i]
            + link_boost
        )
        reranked.append(match)
    return sorted(reranked, key=lambda match: match["score"], reverse=True)[:limit]


def rank_by_embedding(qvec: list[float], docs: list[dict], limit: int):
    scored = [(cosine(qvec, doc["embedding"]), doc) for doc in docs]

    scored.sort(key=lambda x: x[0], reverse=True)
    return [doc for _, doc in scored[:limit]]


def tls_context():
    """Prefer certifi when available; Apple Python often lacks a usable CA path."""
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return None


# Transient relay failures worth retrying: rate limits, gateway/overload 5xx,
# and Anthropic's 529 "overloaded". A single one of these otherwise kills a whole
# index backfill mid-run.
RETRY_STATUSES = {429, 500, 502, 503, 529}
# Seconds to wait before each retry; its length sets the extra-attempt count, so
# (1, 4) means up to three attempts total.
RETRY_BACKOFF = (1, 4)


def is_retryable_error(exc: BaseException) -> bool:
    """True for transient relay failures — retryable HTTP statuses and timeouts.
    A TLS cert-verification failure is not retryable (it falls back to curl)."""
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in RETRY_STATUSES
    if isinstance(exc, TimeoutError):
        return True
    if isinstance(exc, urllib.error.URLError):
        return isinstance(getattr(exc, "reason", None), TimeoutError)
    return False


def with_retries(attempt, backoff=RETRY_BACKOFF, sleep=time.sleep):
    """Call ``attempt`` up to ``len(backoff) + 1`` times, waiting ``backoff[i]``
    seconds before each retry. Non-retryable errors raise immediately; if every
    attempt fails, the last exception propagates unchanged."""
    for wait in backoff:
        try:
            return attempt()
        except Exception as exc:
            if not is_retryable_error(exc):
                raise
            sleep(wait)
    return attempt()


def post_json(url: str, api_key: str, payload: dict) -> dict:
    """POST JSON to the relay, falling back to curl only for local CA failures."""
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    def attempt():
        kwargs = {"context": tls_context()} if tls_context() else {}
        with urllib.request.urlopen(req, timeout=60, **kwargs) as res:
            return json.loads(res.read())

    try:
        return with_retries(attempt)
    except urllib.error.HTTPError as e:
        msg = e.read().decode("utf-8", errors="replace")
        raise SystemExit(f"Relay request failed: HTTP {e.code}: {msg[:500]}")
    except urllib.error.URLError as e:
        if not isinstance(getattr(e, "reason", None), ssl.SSLCertVerificationError):
            raise

    # ponytail: Apple Python may lack a CA bundle; curl uses macOS trust.
    # Pass the bearer token through a mode-600 temp file (`-H @file`) rather than
    # argv, so the secret is not visible to `ps` while the request runs.
    header_file = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", suffix=".hdr", delete=False
    )
    try:
        os.chmod(header_file.name, 0o600)
        header_file.write(f"Authorization: Bearer {api_key}\n")
        header_file.close()
        run = subprocess.run(
            [
                "curl",
                "-sS",
                "--fail-with-body",
                url,
                "-H",
                f"@{header_file.name}",
                "-H",
                "Content-Type: application/json",
                "--data-binary",
                "@-",
            ],
            input=body,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    finally:
        os.unlink(header_file.name)
    if run.returncode:
        raise SystemExit(run.stderr.decode("utf-8", errors="replace") or run.stdout[:500])
    return json.loads(run.stdout)


def _truthy(value: str) -> bool:
    return value.strip().lower() not in ("0", "false", "no", "off", "")


def stream_enabled() -> bool:
    """Whether `ask`/`chat` stream the answer token by token (RAG_STREAM, default on)."""
    return _truthy(os.environ.get("RAG_STREAM", "1"))


def sse_content(line: str) -> str | None:
    """Pull the text delta out of one OpenAI-style SSE ``data:`` line, or None for
    a comment, keepalive, ``[DONE]``, non-JSON, or a delta with no content."""
    if not line.startswith("data:"):
        return None
    payload = line[len("data:"):].strip()
    if not payload or payload == "[DONE]":
        return None
    try:
        obj = json.loads(payload)
    except json.JSONDecodeError:
        return None
    for choice in obj.get("choices", []):
        delta = (choice.get("delta") or {}).get("content")
        if delta:
            return delta
    return None


def post_stream(url: str, api_key: str, payload: dict, on_delta) -> str:
    """POST with ``stream: true`` and call ``on_delta(text)`` for each token delta,
    returning the full accumulated text. Retries the initial connection like
    ``post_json``; on the local-CA fallback it makes one buffered request and emits
    the whole answer at once (correct text, just not incremental)."""
    body = json.dumps({**payload, "stream": True}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    def attempt():
        kwargs = {"context": tls_context()} if tls_context() else {}
        return urllib.request.urlopen(req, timeout=120, **kwargs)

    try:
        res = with_retries(attempt)
    except urllib.error.HTTPError as e:
        msg = e.read().decode("utf-8", errors="replace")
        raise SystemExit(f"Relay request failed: HTTP {e.code}: {msg[:500]}")
    except urllib.error.URLError as e:
        if not isinstance(getattr(e, "reason", None), ssl.SSLCertVerificationError):
            raise
        # Local CA failure: fall back to a buffered request and emit it in one go.
        data = post_json(url, api_key, payload)
        text = data["choices"][0]["message"]["content"]
        on_delta(text)
        return text

    parts = []
    with res:
        for raw in res:
            delta = sse_content(raw.decode("utf-8", errors="replace").strip())
            if delta:
                parts.append(delta)
                on_delta(delta)
    return "".join(parts)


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


def embedding_input(path: str, heading: str, text: str) -> str:
    """Embed source location with text so note names and headings remain searchable."""
    bits = [path]
    if heading:
        bits.append(heading)
    bits.append(text)
    return "\n".join(bits)


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    base_url, api_key = embed_config()
    data = post_json(
        f"{base_url}/embeddings",
        api_key,
        {"model": EMBED_MODEL, "input": texts},
    )
    items = data["data"]
    if all("index" in item for item in items):
        items = sorted(items, key=lambda item: item["index"])
    vectors = [item["embedding"] for item in items]
    if len(vectors) != len(texts):
        raise SystemExit(f"Embedding count mismatch: expected {len(texts)}, got {len(vectors)}")
    return vectors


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


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def format_context(matches: list[dict]) -> str:
    # Numbered context makes citations cheap: the model can cite [1], [2], etc.
    return "\n\n".join(
        f"[{i}] {m['path']}:{m['start_line']}-{m['end_line']}\n{m['text']}"
        for i, m in enumerate(matches, 1)
    )


# Referential words that signal the question leans on the prior turn ("what is
# its complexity?") rather than introducing a fresh topic.
FOLLOWUP_PRONOUNS = {
    "it", "its", "they", "them", "their", "theirs", "this", "that", "these",
    "those", "he", "she", "his", "her", "hers", "one", "ones", "there",
}


def is_followup(question: str, prior_terms: set[str]) -> bool:
    """A question continues the thread if it uses a referential pronoun or reuses
    a content term from the recent questions; otherwise it is a fresh topic."""
    words = set(re.findall(r"[a-z]+", question.lower()))
    if words & FOLLOWUP_PRONOUNS:
        return True
    return bool(set(keyword_terms(question)) & prior_terms)


def conversation_query(history: list[tuple[str, str]], question: str) -> str:
    """Build the retrieval query for a chat turn. Prior questions are folded in
    only for follow-ups; a topic switch retrieves on the current question alone so
    stale terms do not drag until `/reset`."""
    if not history:
        return question
    prior_questions = [q for q, _ in history[-3:]]
    prior_terms = set().union(*(set(keyword_terms(q)) for q in prior_questions))
    if is_followup(question, prior_terms):
        return f"{' '.join(prior_questions)} {question}"
    return question


def chat_messages(
    question: str,
    matches: list[dict],
    history: list[tuple[str, str]] | None = None,
) -> list[dict]:
    context = format_context(matches)
    prior = ""
    if history:
        turns = "\n\n".join(f"User: {q}\nAssistant: {a}" for q, a in history[-3:])
        prior = f"Conversation so far, for resolving follow-ups only:\n{turns}\n\n"
    return [
        {
            "role": "system",
            "content": (
                "Answer using only the current vault context. "
                "Use the conversation only to understand follow-up wording. "
                "If the context is not enough, say so. Cite sources like [1]."
            ),
        },
        {
            "role": "user",
            "content": f"{prior}Current vault context:\n{context}\n\nQuestion: {question}",
        },
    ]


def chat(
    question: str,
    matches: list[dict],
    history: list[tuple[str, str]] | None = None,
    on_delta=None,
) -> str:
    """Ask the chat endpoint to answer using only the retrieved chunks. When
    ``on_delta`` is given, stream the response and call ``on_delta(text)`` for each
    token delta; either way the full answer text is returned."""
    base_url, api_key = chat_config()
    payload = {
        "model": CHAT_MODEL,
        "temperature": 0.1,
        "messages": chat_messages(question, matches, history),
    }
    url = f"{base_url}/chat/completions"
    if on_delta is not None:
        return post_stream(url, api_key, payload, on_delta)
    data = post_json(url, api_key, payload)
    return data["choices"][0]["message"]["content"]


def cli_filters(args) -> dict:
    since = getattr(args, "since", None)
    return {
        "path": getattr(args, "path", None),
        "folder": getattr(args, "folder", None),
        "tags": getattr(args, "tag", None) or [],
        "since": parse_since(since) if since else None,
    }


def ask(
    db: Path,
    question: str,
    limit: int,
    filters: dict | None = None,
    mode: str = "hybrid",
    candidates: int = DEFAULT_CANDIDATES,
    on_delta=None,
) -> tuple[str, list[dict]]:
    """Answer a one-shot question and return both the answer and its sources so
    the caller can print citations (the [1]/[2] the answer refers to)."""
    con = connect(db)
    return answer_with_matches(con, question, limit, filters, mode, candidates, on_delta=on_delta)


def answer_with_matches(
    con: sqlite3.Connection,
    question: str,
    limit: int,
    filters: dict | None = None,
    mode: str = "hybrid",
    candidates: int = DEFAULT_CANDIDATES,
    history: list[tuple[str, str]] | None = None,
    retrieval_question: str | None = None,
    on_delta=None,
) -> tuple[str, list[dict]]:
    started = time.monotonic()
    search_question = retrieval_question or question
    matches = search_con(con, search_question, limit, filters, mode, candidates)
    if not matches:
        raise SystemExit(no_match_message(con, filters))
    answer = chat(question, matches, history, on_delta)
    log_query(
        con,
        question,
        limit,
        candidates,
        mode,
        matches,
        answer,
        time.monotonic() - started,
        search_question,
    )
    return answer, matches


def stream_printer():
    """An ``on_delta`` callback that writes tokens to stdout as they arrive."""
    def on_delta(text: str):
        sys.stdout.write(text)
        sys.stdout.flush()
    return on_delta


def print_markdown(text: str):
    if not sys.stdout.isatty():
        print(text)
        return
    try:
        run = subprocess.run(["glow", "-"], input=text.encode("utf-8"))
    except FileNotFoundError:
        print(text)
        return
    if run.returncode:
        print(text)


def sources_markdown(matches: list[dict]) -> str:
    lines = ["## Sources"]
    for i, match in enumerate(matches, 1):
        heading = f" - {match['heading']}" if match.get("heading") else ""
        lines.append(f"[{i}] {match['path']}:{match['start_line']}-{match['end_line']}{heading}")
    return "\n".join(lines)


def snippet(text: str, width: int = 160) -> str:
    """One-line preview of a chunk: whitespace collapsed and truncated."""
    collapsed = " ".join((text or "").split())
    return collapsed if len(collapsed) <= width else collapsed[: width - 1] + "…"


def _fmt_num(value, spec: str) -> str:
    return format(value, spec) if isinstance(value, (int, float)) else "-"


def format_search_results(matches: list[dict]) -> str:
    """Render `search` output: one header line per match plus a snippet, no LLM."""
    if not matches:
        return "No chunks matched."
    lines = []
    for rank, m in enumerate(matches, 1):
        heading = f"  {m['heading']}" if m.get("heading") else ""
        lines.append(
            f"{rank}\t{_fmt_num(m.get('score'), '.3f')}\t{m.get('source', '')}\t"
            f"{m['path']}:{m['start_line']}-{m['end_line']}{heading}"
        )
        lines.append(f"\t{snippet(m.get('text', ''))}")
    return "\n".join(lines)


def chat_loop(
    db: Path,
    limit: int,
    filters: dict | None = None,
    mode: str = "hybrid",
    candidates: int = DEFAULT_CANDIDATES,
):
    con = connect(db)
    history: list[tuple[str, str]] = []
    print("RAG chat mode. Type /exit or press Ctrl-D to quit.")
    while True:
        try:
            question = input("rag> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question == "/reset":
            history.clear()
            print("History cleared.")
            continue
        if question in {"/exit", "/quit", ":q", "exit", "quit"}:
            break
        on_delta = stream_printer() if stream_enabled() else None
        # A transient relay error (429/5xx) or a filter that matches nothing
        # raises SystemExit inside answer_with_matches. Catch it so one bad turn
        # does not kill the session and lose the conversation history.
        try:
            answer, matches = answer_with_matches(
                con,
                question,
                limit,
                filters,
                mode,
                candidates,
                history,
                conversation_query(history, question),
                on_delta=on_delta,
            )
        except (SystemExit, Exception) as exc:
            if on_delta:
                print()  # end any partially streamed line
            print(f"Error: {exc}")
            continue
        if on_delta:
            print(f"\n\n{sources_markdown(matches)}")
        else:
            print_markdown(f"{answer}\n\n{sources_markdown(matches)}")
        history.append((question, answer))


def log_query(
    con: sqlite3.Connection,
    question: str,
    limit: int,
    candidates: int,
    mode: str,
    matches: list[dict],
    answer: str,
    elapsed_s: float,
    retrieval_question: str | None = None,
) -> int:
    """Store one query trace in SQLite so bad answers can be debugged later."""
    cur = con.execute(
        """
        INSERT INTO queries
          (question, retrieval_question, limit_n, candidate_n, search_mode, chat_model, embed_model,
           answer, latency_ms)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            question,
            retrieval_question,
            limit,
            candidates,
            mode,
            CHAT_MODEL,
            EMBED_MODEL,
            answer,
            round(elapsed_s * 1000),
        ),
    )
    query_id = cur.lastrowid
    for rank, match in enumerate(matches, 1):
        con.execute(
            """
            INSERT INTO query_matches
              (query_id, rank, chunk_id, path, heading, start_line, end_line,
               distance, score, source)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                query_id,
                rank,
                match["id"],
                match["path"],
                match.get("heading", ""),
                match["start_line"],
                match["end_line"],
                match.get("distance"),
                match.get("score"),
                match.get("source"),
            ),
        )
    con.commit()
    return query_id


def recent_logs(db: Path, limit: int):
    con = connect(db)
    return con.execute(
        """
        SELECT id, created_at, latency_ms, COALESCE(search_mode, ''), question
        FROM queries
        ORDER BY id DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()


def query_detail(db: Path, query_id: int):
    """Fetch one stored query and its ranked matches, or None if the id is unknown."""
    con = connect(db)
    row = con.execute(
        """
        SELECT id, created_at, question, retrieval_question, limit_n, candidate_n,
               search_mode, chat_model, embed_model, latency_ms, answer
        FROM queries WHERE id = ?
        """,
        (query_id,),
    ).fetchone()
    if not row:
        return None
    matches = con.execute(
        """
        SELECT rank, chunk_id, path, heading, start_line, end_line, distance, score, source
        FROM query_matches WHERE query_id = ? ORDER BY rank
        """,
        (query_id,),
    ).fetchall()
    return row, matches


def format_query_detail(row, matches) -> str:
    """Render `logs --id N`: the stored query plus the chunks it retrieved."""
    (qid, created_at, question, retrieval_question, limit_n, candidate_n,
     search_mode, chat_model, embed_model, latency_ms, answer) = row
    lines = [
        f"query {qid}\t{created_at}\t{latency_ms}ms\tmode={search_mode or ''}",
        f"question:  {question}",
    ]
    if retrieval_question and retrieval_question != question:
        lines.append(f"retrieval: {retrieval_question}")
    lines.append(
        f"limit={limit_n} candidates={candidate_n} chat={chat_model} embed={embed_model}"
    )
    lines.append(f"matches ({len(matches)}):")
    for rank, chunk_id, path, heading, start_line, end_line, distance, score, source in matches:
        head = f"  {heading}" if heading else ""
        lines.append(
            f"  [{rank}] {source or ''}\tdist={_fmt_num(distance, '.4f')} "
            f"score={_fmt_num(score, '.3f')}\t{path}:{start_line}-{end_line}{head}"
        )
    lines.append("")
    lines.append("answer:")
    lines.append(answer)
    return "\n".join(lines)


def load_eval_cases(path: Path) -> list[dict]:
    cases = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        case = json.loads(line)
        if not case.get("question") or not case.get("expected_paths"):
            raise SystemExit(f"{path}:{line_no} needs question and expected_paths")
        cases.append(case)
    return cases


def first_hit_rank(case: dict, matches: list[dict]) -> int:
    """1-based rank of the first match whose path or chunk id is expected, else 0.
    Rank drives both hit-rate@k (rank > 0) and MRR (1/rank)."""
    expected_paths = set(case["expected_paths"])
    expected_chunks = set(case.get("expected_chunk_ids", []))
    for rank, match in enumerate(matches, 1):
        if match["path"] in expected_paths or match["id"] in expected_chunks:
            return rank
    return 0


def eval_hit(case: dict, matches: list[dict]) -> bool:
    return first_hit_rank(case, matches) > 0


def eval_metrics(ranks: list[int]) -> dict:
    """hit-rate@k and mean reciprocal rank from per-case first-hit ranks (0 = miss).

    Binary any-hit cannot tell whether a chunking or reranker change helped or
    only reshuffled the winners; MRR rewards ranking the right note higher, so
    P2 changes can be compared instead of guessed at."""
    n = len(ranks)
    hits = sum(1 for r in ranks if r)
    mrr = sum(1 / r for r in ranks if r) / n if n else 0.0
    return {"n": n, "hits": hits, "hit_rate": hits / n if n else 0.0, "mrr": mrr}


def run_eval(
    db: Path,
    path: Path,
    limit: int,
    mode: str = "hybrid",
    candidates: int = DEFAULT_CANDIDATES,
    compare: bool = False,
) -> dict:
    """Score the eval set and print hit-rate@k and MRR. ``compare`` runs all three
    retrieval modes in one pass so their metrics sit side by side."""
    cases = load_eval_cases(path)
    modes = ["hybrid", "vector", "keyword"] if compare else [mode]
    summary = {}
    for m in modes:
        ranks = []
        for case in cases:
            matches = search(db, case["question"], limit, mode=m, candidates=candidates)
            rank = first_hit_rank(case, matches)
            ranks.append(rank)
            if not compare:
                status = "PASS" if rank else "FAIL"
                pos = f"@{rank}" if rank else "-"
                got = ", ".join(match["path"] for match in matches[:3])
                print(f"{status}\t{pos:>3}\t{case['question']}\tgot: {got}")
        summary[m] = eval_metrics(ranks)
    print()
    print(f"metrics @k={limit}, candidates={candidates}  (n={len(cases)} cases)")
    print(f"{'mode':<8}{'hit-rate':>10}{'MRR':>8}")
    for m in modes:
        s = summary[m]
        print(f"{m:<8}{s['hit_rate'] * 100:>9.1f}%{s['mrr']:>8.3f}")
    return summary


def selftest():
    """Minimal regression check for chunking, schema migration, and vector ranking."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        note = root / "Algorithms.md"
        note.write_text(
            "# Search\nBinary search halves a sorted list.\n\n# Graphs\nBFS uses a queue.\n",
            encoding="utf-8",
        )
        db = root / "test.sqlite3"
        con = connect(db)
        cols = {row[1] for row in con.execute("PRAGMA table_info(chunks)")}
        assert {"embedding", "embedding_model"} <= cols
        query_cols = {row[1] for row in con.execute("PRAGMA table_info(queries)")}
        assert {"question", "retrieval_question", "answer", "latency_ms"} <= query_cols
        chunks = list(markdown_chunks(note, "Algorithms.md"))
        assert chunks[0]["heading"] == "Search"
        assert "halves" in chunks[0]["text"]
        # Fence-aware chunking: a ``#`` line inside a code fence is not a heading
        # and must not split the section (P0-1).
        fenced = root / "Fenced.md"
        fenced.write_text(
            "# Real Heading\n"
            "Intro line.\n"
            "```sh\n"
            "# shell comment, not a heading\n"
            "#include <stdio.h>\n"
            "echo hi\n"
            "```\n"
            "More text after the fence.\n",
            encoding="utf-8",
        )
        fenced_chunks = list(markdown_chunks(fenced, "Fenced.md"))
        assert len(fenced_chunks) == 1
        assert fenced_chunks[0]["heading"] == "Real Heading"
        assert "shell comment" in fenced_chunks[0]["text"]
        assert not is_heading("#include <stdio.h>")
        assert is_heading("## Real Heading")
        # P2-3: a leading YAML frontmatter block is stripped from chunk text, its
        # tags are parsed, and body citations keep real file line numbers.
        fm_note = root / "Clip.md"
        fm_note.write_text(
            "---\n"
            'title: "A Clip"\n'
            "author:\n"
            '  - "[[Someone]]"\n'
            "tags:\n"
            '  - "clippings"\n'
            "  - reading\n"
            "---\n"
            "# Body Heading\n"
            "The actual note content.\n",
            encoding="utf-8",
        )
        fm_chunks = list(markdown_chunks(fm_note, "Clip.md"))
        assert len(fm_chunks) == 1
        assert fm_chunks[0]["heading"] == "Body Heading"
        assert "title:" not in fm_chunks[0]["text"]
        assert "The actual note content." in fm_chunks[0]["text"]
        assert fm_chunks[0]["start_line"] == 9  # frontmatter is lines 1-8; body at 9
        fm_text = fm_note.read_text(encoding="utf-8")
        assert frontmatter_tags(split_frontmatter(fm_text.splitlines())[0]) == [
            "clippings",
            "reading",
        ]
        assert "clippings" in chunk_metadata("Clip.md", fm_text, 0)["tags"]
        # Flow-list and scalar tag forms, and author's block list is not harvested.
        assert frontmatter_tags(["tags: [a, b, c]"]) == ["a", "b", "c"]
        assert frontmatter_tags(["tags: solo"]) == ["solo"]
        assert split_frontmatter(["no frontmatter here"]) == ([], 1)
        # An unterminated block is treated as ordinary content, not eaten.
        assert split_frontmatter(["---", "title: x", "body"]) == ([], 1)
        # P3-1: content-hash chunk ids are deterministic and depend on all three
        # of path, heading, and text.
        cid = chunk_id("A.md", "Search", "Binary search halves a list.")
        assert cid == chunk_id("A.md", "Search", "Binary search halves a list.")
        assert len(cid) == 16
        assert cid != chunk_id("A.md", "Graphs", "Binary search halves a list.")
        assert cid != chunk_id("B.md", "Search", "Binary search halves a list.")
        assert cid != chunk_id("A.md", "Search", "Binary search halves a sorted list.")
        # The id follows content, not position: adding a section above leaves the
        # unchanged sections' ids intact (so their embeddings survive a re-chunk).
        stable = root / "Stable.md"
        stable.write_text("# One\nAlpha content.\n\n# Two\nBeta content.\n", encoding="utf-8")
        before = {c["heading"]: c["id"] for c in markdown_chunks(stable, "Stable.md")}
        stable.write_text(
            "# Zero\nNew top section.\n\n# One\nAlpha content.\n\n# Two\nBeta content.\n",
            encoding="utf-8",
        )
        after = {c["heading"]: c["id"] for c in markdown_chunks(stable, "Stable.md")}
        assert before["One"] == after["One"] and before["Two"] == after["Two"]
        assert "Zero" in after
        # Hidden/excluded directories are skipped by the index scan (P0-2).
        (root / ".trash").mkdir()
        (root / ".trash" / "deleted.md").write_text("# Deleted\nold\n", encoding="utf-8")
        (root / "Notes").mkdir()
        (root / "Notes" / "keep.md").write_text("# Keep\nreal\n", encoding="utf-8")
        scanned = [
            p.relative_to(root).as_posix()
            for p in sorted(root.rglob("*.md"))
            if not is_hidden_or_excluded(p.relative_to(root), set())
        ]
        assert "Notes/keep.md" in scanned
        assert ".trash/deleted.md" not in scanned
        assert is_hidden_or_excluded(Path(".obsidian/app.md"), set())
        assert is_hidden_or_excluded(Path("Template/boilerplate.md"), {"Template"})
        assert not is_hidden_or_excluded(Path("Notes/note.md"), {"Template"})
        con.execute(
            """
            INSERT INTO chunks
              (id, path, heading, start_line, end_line, text,
               folder, filename, tags, modified_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "Algorithms.md:1",
                "Algorithms.md",
                "Search",
                1,
                2,
                "Binary search halves a sorted list.",
                "",
                "Algorithms.md",
                "[]",
                0,
            ),
        )
        assert rebuild_fts(con) == 1
        assert fts_query("what is binary search?") == '"binary" OR "search"'
        assert fts_search(con, "binary search", 1)[0]["path"] == "Algorithms.md"
        assert merge_matches(
            [{"id": "a", "path": "A.md", "score": 0.0, "source": "vector"}],
            [{"id": "a", "path": "A.md", "score": 0.0, "source": "keyword"}],
            1,
        )[0]["source"] == "vector+keyword"
        # P2-2: min-max normalizes the first-stage signal to [0, 1] so it blends
        # with lexical overlap instead of being ~60x smaller.
        assert minmax_norm([1.0, 3.0, 2.0]) == [0.0, 1.0, 0.5]
        assert minmax_norm([5.0, 5.0]) == [0.0, 0.0]
        # Word-boundary matching: "search" is a token in "vector search index" but
        # not in "deep research notes" (the old substring test matched both).
        assert "search" in set(keyword_terms("vector search index"))
        assert "search" not in set(keyword_terms("deep research notes"))
        # Lexical overlap still rescues a strong exact match from a middling
        # first-stage rank: the exact hit at rank 2 outranks the non-match at rank 1.
        rescued = rerank_matches(
            "binary search",
            [
                {"id": "top", "path": "A.md", "heading": "", "text": "graph traversal"},
                {"id": "hit", "path": "B.md", "heading": "", "text": "binary search halves a list"},
                {"id": "bot", "path": "C.md", "heading": "", "text": "hash tables"},
            ],
            1,
        )
        assert rescued[0]["id"] == "hit"
        docs = [
            {"path": "Search.md", "embedding": [1.0, 0.0]},
            {"path": "Graphs.md", "embedding": [0.0, 1.0]},
        ]
        assert rank_by_embedding([0.9, 0.1], docs, 1)[0]["path"] == "Search.md"
        history = [("what are my binary search notes?", "Binary search halves a sorted list.")]
        # P2-5: a pronoun follow-up folds in the prior question for retrieval.
        assert conversation_query(history, "what is its complexity?") == (
            "what are my binary search notes? what is its complexity?"
        )
        # A shared-term continuation also keeps the prior context.
        assert conversation_query(history, "show me more binary search variants") == (
            "what are my binary search notes? show me more binary search variants"
        )
        # A topic switch (no pronoun, no term overlap) retrieves on its own so
        # stale terms do not leak in.
        assert conversation_query(history, "how do I reload my zsh configuration?") == (
            "how do I reload my zsh configuration?"
        )
        assert conversation_query([], "first question") == "first question"
        messages = chat_messages(
            "what is its complexity?",
            [
                {
                    "path": "Algorithms.md",
                    "start_line": 1,
                    "end_line": 2,
                    "text": "Binary search is O(log n).",
                }
            ],
            history,
        )
        assert "Conversation so far" in messages[-1]["content"]
        assert "Current vault context" in messages[-1]["content"]
        assert "only the current vault context" in messages[0]["content"]
        source_text = sources_markdown(
            [{"path": "Algorithms.md", "heading": "Search", "start_line": 1, "end_line": 2}]
        )
        assert "[1] Algorithms.md:1-2 - Search" in source_text
        # P1-5: search/logs formatting helpers.
        assert snippet("a  b\n\nc") == "a b c"
        assert snippet("x" * 200, 10).endswith("…") and len(snippet("x" * 200, 10)) == 10
        rendered = format_search_results(
            [
                {
                    "path": "A.md",
                    "heading": "Search",
                    "start_line": 1,
                    "end_line": 2,
                    "score": 0.5,
                    "source": "vector+keyword",
                    "text": "Binary  search\nhalves a list.",
                }
            ]
        )
        assert "1\t0.500\tvector+keyword\tA.md:1-2  Search" in rendered
        assert "Binary search halves a list." in rendered
        assert format_search_results([]) == "No chunks matched."
        assert extract_tags("# Search\nUse #algorithm and #cs/search") == [
            "algorithm",
            "cs/search",
        ]
        # Tags inside code fences are not Obsidian tags (P0-1).
        assert extract_tags(
            "```c\n#include <stdio.h>\n#define X 1\n```\nSee #realtag here."
        ) == ["realtag"]
        assert metadata_matches(
            {"path": "Recipes/shell-recipes.md", "folder": "Tricks", "tags": ["shell"]},
            {"path": "Tricks/%", "folder": "Tricks", "tags": ["shell"]},
        )
        assert not metadata_matches(
            {"path": "Recipes/shell-recipes.md", "folder": "Tricks", "tags": ["shell"]},
            {"tags": ["python"]},
        )
        # P2-6: --since parsing and the modified_at filter.
        assert parse_since("2026-01-01") == int(
            datetime.datetime.strptime("2026-01-01", "%Y-%m-%d").timestamp()
        )
        assert parse_since("7d") <= int(time.time()) - 7 * 86400 + 2
        assert parse_since("2w") <= int(time.time()) - 14 * 86400 + 2
        cutoff = parse_since("2026-01-01")
        assert metadata_matches(
            {"path": "a.md", "folder": "", "tags": [], "modified_at": cutoff + 10}, {"since": cutoff}
        )
        assert not metadata_matches(
            {"path": "a.md", "folder": "", "tags": [], "modified_at": cutoff - 10}, {"since": cutoff}
        )
        # Recency is a tiny additive tiebreak: with equal relevance the newer
        # chunk scores exactly RERANK_RECENCY_WEIGHT higher, not enough to override
        # a real first-stage or overlap gap.
        recency = rerank_matches(
            "graph search",
            [
                {"id": "old", "path": "A.md", "heading": "", "text": "graph search", "modified_at": 1000},
                {"id": "new", "path": "A.md", "heading": "", "text": "graph search", "modified_at": 2000},
            ],
            2,
        )
        scored = {m["id"]: m["score"] for m in recency}
        # old is rank 1 (fs_norm 1.0, recency_norm 0.0); new is rank 2 (fs 0.0, recency 1.0).
        assert abs(scored["old"] - (RERANK_FS_WEIGHT + 1.0)) < 1e-9
        assert abs(scored["new"] - (1.0 + RERANK_RECENCY_WEIGHT)) < 1e-9
        # P2-4: wikilink extraction, resolution, and neighbor boost.
        assert extract_wikilinks(
            "See [[Graphs]] and [[Trees|tree notes]] and [[CodingProblems#Heading]]."
        ) == ["Graphs", "CodingProblems", "Trees"]
        # Comma-bearing array literals are dropped; fenced code is stripped first.
        assert extract_wikilinks("[[Graphs]] and [[1, 2]] and [[r0, c0]]") == ["Graphs"]
        assert extract_wikilinks("```\n[[1,3]]\n```\n[[Trees]]") == ["Trees"]
        con.execute(
            """
            INSERT INTO chunks
              (id, path, heading, start_line, end_line, text,
               folder, filename, tags, modified_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("Graphs.md:1", "Graphs.md", "Graphs", 1, 2, "BFS uses a queue.", "", "Graphs.md", "[]", 0),
        )
        con.execute("INSERT INTO links (src_path, target) VALUES (?, ?)", ("Algorithms.md", "Graphs"))
        con.execute("INSERT INTO links (src_path, target) VALUES (?, ?)", ("Algorithms.md", "Algorithms"))
        # 'Graphs' resolves to Graphs.md; the 'Algorithms' self-link is excluded.
        assert resolve_links(con, ["Algorithms.md"]) == {"Graphs.md"}
        boosted = apply_link_boost(
            con,
            [
                {"path": "Algorithms.md", "source": "vector"},
                {"path": "Graphs.md", "source": "keyword"},
            ],
            seed=1,
        )
        assert "link" in boosted[1]["source"] and "link" not in boosted[0]["source"]
        # The reranker turns the link tag into a bounded score bump.
        assert LINK_BOOST > 0
        # P1-1a: --path is case-insensitive, like SQL LIKE, so a lowercase pattern
        # still matches a capitalized note name.
        assert like("Algorithms.md", "algorithm%")
        assert like("Recipes/shell-recipes.md", "tricks/%")
        assert not like("Algorithms.md", "graph%")
        # P1-1b: repeated --tag values are OR'd — a chunk with any wanted tag matches.
        assert metadata_matches(
            {"path": "x.md", "folder": "", "tags": ["shell"]},
            {"tags": ["python", "shell"]},
        )
        # P1-1c: an empty index and filters-matched-nothing are distinct messages.
        empty_db = connect(root / "empty.sqlite3")
        assert "index" in no_match_message(empty_db, None)
        assert "filters" in no_match_message(con, {"path": "Zzz%"})
        assert "question" in no_match_message(con, None)
        qid = log_query(
            con,
            "binary search?",
            1,
            1,
            "vector",
            [
                {
                    "id": "Algorithms.md:1",
                    "path": "Algorithms.md",
                    "heading": "Search",
                    "start_line": 1,
                    "end_line": 2,
                    "distance": 0.1,
                }
            ],
            "Binary search halves a sorted list.",
            0.01,
            "expanded binary search?",
        )
        assert con.execute("SELECT COUNT(*) FROM query_matches WHERE query_id = ?", (qid,)).fetchone()[0] == 1
        logged = con.execute("SELECT retrieval_question FROM queries WHERE id = ?", (qid,)).fetchone()[0]
        assert logged == "expanded binary search?"
        # P1-5: `logs --id N` renders one stored query and its matches.
        detail = query_detail(db, qid)
        assert detail is not None
        detail_text = format_query_detail(*detail)
        assert f"query {qid}" in detail_text
        assert "question:  binary search?" in detail_text
        assert "retrieval: expanded binary search?" in detail_text
        assert "Algorithms.md:1-2" in detail_text
        assert "Binary search halves a sorted list." in detail_text
        assert query_detail(db, 999999) is None
        assert eval_hit({"expected_paths": ["Algorithms.md"]}, [{"path": "Algorithms.md", "id": "x"}])
        assert not eval_hit({"expected_paths": ["Graphs.md"]}, [{"path": "Algorithms.md", "id": "x"}])
        # P2-1: first-hit rank and hit-rate@k / MRR metrics.
        assert first_hit_rank(
            {"expected_paths": ["A.md"]},
            [{"path": "B.md", "id": "x"}, {"path": "A.md", "id": "y"}],
        ) == 2
        assert first_hit_rank({"expected_paths": ["Z.md"]}, [{"path": "A.md", "id": "x"}]) == 0
        assert first_hit_rank(
            {"expected_paths": [], "expected_chunk_ids": ["c1"]},
            [{"path": "A.md", "id": "c1"}],
        ) == 1
        metrics = eval_metrics([1, 2, 0, 0])
        assert metrics["n"] == 4 and metrics["hits"] == 2
        assert abs(metrics["hit_rate"] - 0.5) < 1e-9
        assert abs(metrics["mrr"] - (1 + 0.5) / 4) < 1e-9
        assert eval_metrics([])["mrr"] == 0.0 and eval_metrics([])["hit_rate"] == 0.0
        # P1-4: transient relay errors retry with backoff, then succeed. Sleep is
        # stubbed so the test does not actually wait.
        no_sleep = lambda _s: None
        calls = []

        def flaky():
            calls.append(1)
            if len(calls) < 3:
                raise urllib.error.HTTPError("u", 503, "overloaded", {}, None)
            return {"ok": True}

        assert with_retries(flaky, backoff=(0, 0), sleep=no_sleep) == {"ok": True}
        assert len(calls) == 3
        # A non-retryable status (400) fails immediately without retrying.
        tries = []

        def bad_request():
            tries.append(1)
            raise urllib.error.HTTPError("u", 400, "bad", {}, None)

        try:
            with_retries(bad_request, backoff=(0, 0), sleep=no_sleep)
            assert False, "expected HTTPError to propagate"
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        assert len(tries) == 1
        # A retryable status that never recovers re-raises the last error.
        persistent = []

        def always_503():
            persistent.append(1)
            raise urllib.error.HTTPError("u", 503, "overloaded", {}, None)

        try:
            with_retries(always_503, backoff=(0, 0), sleep=no_sleep)
            assert False, "expected HTTPError after exhausting retries"
        except urllib.error.HTTPError as exc:
            assert exc.code == 503
        assert len(persistent) == 3
        assert is_retryable_error(TimeoutError())
        assert is_retryable_error(urllib.error.URLError(TimeoutError()))
        assert is_retryable_error(urllib.error.HTTPError("u", 429, "slow", {}, None))
        assert not is_retryable_error(urllib.error.HTTPError("u", 404, "gone", {}, None))
        assert not is_retryable_error(urllib.error.URLError(ssl.SSLCertVerificationError()))
        # P3-2: SSE delta parsing and the RAG_STREAM toggle.
        assert sse_content('data: {"choices":[{"delta":{"content":"Hel"}}]}') == "Hel"
        assert sse_content('data: {"choices":[{"delta":{"content":"lo"}}]}') == "lo"
        assert sse_content("data: [DONE]") is None
        assert sse_content(": keepalive comment") is None
        assert sse_content('data: {"choices":[{"delta":{"role":"assistant"}}]}') is None
        assert sse_content("data: not json") is None
        # Reassembling deltas reconstructs the full message.
        events = [
            'data: {"choices":[{"delta":{"content":"Bin"}}]}',
            'data: {"choices":[{"delta":{"content":"ary"}}]}',
            "data: [DONE]",
        ]
        assert "".join(d for d in map(sse_content, events) if d) == "Binary"
        assert _truthy("1") and _truthy("true") and _truthy("yes") and _truthy("on")
        assert not _truthy("0") and not _truthy("false") and not _truthy("") and not _truthy("off")
        # Endpoint resolution: service-specific var wins, shared var is the fallback,
        # trailing slash trimmed, and missing config raises a clear error.
        embed_vars = (("RAG_EMBED_BASE_URL",) + SHARED_URL_VARS, ("RAG_EMBED_API_KEY",) + SHARED_KEY_VARS)
        assert resolve_endpoint(
            {"RAG_EMBED_BASE_URL": "https://embed/", "RAG_API_KEY": "k"}, *embed_vars, "embedding"
        ) == ("https://embed", "k")
        chat_vars = (("RAG_CHAT_BASE_URL",) + SHARED_URL_VARS, ("RAG_CHAT_API_KEY",) + SHARED_KEY_VARS)
        assert resolve_endpoint(
            {"RAG_BASE_URL": "https://relay", "OPENAI_API_KEY": "sk"}, *chat_vars, "chat"
        ) == ("https://relay", "sk")
        try:
            resolve_endpoint({}, *embed_vars, "embedding")
            assert False, "expected SystemExit on missing config"
        except SystemExit:
            pass
        # P3-3: MCP JSON-RPC dispatch (pure; no stdio, no relay).
        init = mcp_handle(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize",
             "params": {"protocolVersion": "2025-06-18"}},
            con, root,
        )
        assert init["result"]["protocolVersion"] == "2025-06-18"
        assert "tools" in init["result"]["capabilities"]
        assert init["result"]["serverInfo"]["name"] == "vault-rag"
        # An older client version is echoed back (honored) per the spec.
        assert mcp_handle(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize",
             "params": {"protocolVersion": "2024-11-05"}},
            con, root,
        )["result"]["protocolVersion"] == "2024-11-05"
        # Notifications get no reply.
        assert mcp_handle({"jsonrpc": "2.0", "method": "notifications/initialized"}, con, root) is None
        # tools/list advertises both tools with object input schemas.
        listed = mcp_handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, con, root)
        assert {t["name"] for t in listed["result"]["tools"]} == {"search", "get_note"}
        assert all(t["inputSchema"]["type"] == "object" for t in listed["result"]["tools"])
        # ping -> {}, unknown method -> -32601, unknown tool -> -32602.
        assert mcp_handle({"jsonrpc": "2.0", "id": 3, "method": "ping"}, con, root)["result"] == {}
        assert mcp_handle({"jsonrpc": "2.0", "id": 4, "method": "nope"}, con, root)["error"]["code"] == -32601
        assert mcp_handle(
            {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "bogus", "arguments": {}}},
            con, root,
        )["error"]["code"] == -32602
        # get_note reads only indexed paths: a traversal path is rejected as isError.
        assert mcp_handle(
            {"jsonrpc": "2.0", "id": 6, "method": "tools/call",
             "params": {"name": "get_note", "arguments": {"path": "../secret.md"}}},
            con, root,
        )["result"]["isError"] is True
        # get_note returns the requested line range of an indexed note.
        (root / "McpNote.md").write_text("line one\nline two\nline three\n", encoding="utf-8")
        con.execute("INSERT INTO files (path, hash) VALUES (?, ?)", ("McpNote.md", "h"))
        note_result = mcp_handle(
            {"jsonrpc": "2.0", "id": 7, "method": "tools/call",
             "params": {"name": "get_note", "arguments": {"path": "McpNote.md", "start_line": 2, "end_line": 3}}},
            con, root,
        )["result"]
        assert note_result["isError"] is False
        assert "line two" in note_result["content"][0]["text"]
        assert "line one" not in note_result["content"][0]["text"]
        # Scheduled-index helpers (pure; no launchctl/filesystem side effects).
        assert parse_hhmm("23:00") == (23, 0)
        assert parse_hhmm("9:30") == (9, 30)
        for bad in ("24:00", "12:60", "nope", "1200"):
            try:
                parse_hhmm(bad)
                assert False, f"expected SystemExit for {bad!r}"
            except SystemExit:
                pass
        plist = launchd_plist(Path("/x/daily-index.sh"), 23, 0)
        assert "com.vault-rag.daily-index" in plist
        assert "<integer>23</integer>" in plist and "/x/daily-index.sh" in plist
        assert cron_line(Path("/x/daily-index.sh"), 7, 5) == "5 7 * * * /x/daily-index.sh"


# ---- MCP server (stdio JSON-RPC) -------------------------------------------
# Exposes vault retrieval as MCP tools so an agent (Claude Code, other clients)
# can query the vault directly instead of shelling out to the CLI and scraping
# stdout. Hand-rolled rather than the `mcp` SDK: the surface we need is small and
# stable, and the SDK's dependency tree would dwarf this project's one non-stdlib
# dependency. Shapes verified against the MCP 2025-06-18 spec.
MCP_PROTOCOL_VERSION = "2025-06-18"
MCP_SERVER_INFO = {"name": "vault-rag", "version": "0.1.0"}
MCP_INSTRUCTIONS = (
    "Search a personal Obsidian vault. Call `search` to retrieve the most "
    "relevant note chunks with citations, then `get_note` to read more of a note "
    "around a hit."
)
# Cap get_note output so one call to a huge note (CodingProblems is ~79k lines)
# cannot flood the agent's context.
MCP_NOTE_CHAR_CAP = 20000


def mcp_tools() -> list[dict]:
    """Tool definitions advertised via tools/list."""
    filter_props = {
        "path": {"type": "string", "description": "SQL-LIKE relative path filter, e.g. 'Tricks/%'."},
        "folder": {"type": "string", "description": "Exact relative folder filter, e.g. 'Tricks'."},
        "tag": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Obsidian tags with or without #; a chunk matches any of them (OR).",
        },
        "since": {"type": "string", "description": "Only notes modified since, e.g. '30d', '2w', '12h', or '2026-01-31'."},
    }
    return [
        {
            "name": "search",
            "description": (
                "Search the Obsidian vault and return the most relevant note chunks "
                "with citations (path:start-end), heading, retrieval source, score, "
                "and full chunk text. Retrieval only, no chat model."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Natural-language search query."},
                    "limit": {"type": "integer", "description": "Max chunks to return (default 6)."},
                    "candidates": {"type": "integer", "description": "First-stage pool size before reranking (default 30)."},
                    "mode": {"type": "string", "enum": ["hybrid", "vector", "keyword"], "description": "Retrieval mode (default hybrid)."},
                    **filter_props,
                },
                "required": ["query"],
            },
        },
        {
            "name": "get_note",
            "description": (
                "Read the full text of an indexed vault note, or a line range within "
                "it, to expand context around a search hit. Only notes already in the "
                "index can be read."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative note path exactly as returned by search, e.g. 'coding-problems.md'."},
                    "start_line": {"type": "integer", "description": "1-based first line to return (optional)."},
                    "end_line": {"type": "integer", "description": "1-based last line to return (optional)."},
                },
                "required": ["path"],
            },
        },
    ]


def format_mcp_matches(matches: list[dict]) -> str:
    """Render search matches for an agent: citation header plus full chunk text."""
    blocks = []
    for i, m in enumerate(matches, 1):
        heading = f" - {m['heading']}" if m.get("heading") else ""
        blocks.append(
            f"[{i}] {m['path']}:{m['start_line']}-{m['end_line']}{heading}\n"
            f"source={m.get('source', '')} score={_fmt_num(m.get('score'), '.3f')}\n"
            f"{m['text']}"
        )
    return "\n\n".join(blocks)


def mcp_search_tool(con: sqlite3.Connection, vault: Path, args: dict) -> str:
    query = (args.get("query") or "").strip()
    if not query:
        raise ValueError("search requires a non-empty 'query'.")
    filters = {
        "path": args.get("path"),
        "folder": args.get("folder"),
        "tags": args.get("tag") or [],
        "since": parse_since(args["since"]) if args.get("since") else None,
    }
    matches = search_con(
        con,
        query,
        int(args.get("limit", 6)),
        filters,
        args.get("mode", "hybrid"),
        int(args.get("candidates", DEFAULT_CANDIDATES)),
    )
    return format_mcp_matches(matches) if matches else no_match_message(con, filters)


def mcp_get_note_tool(con: sqlite3.Connection, vault: Path, args: dict) -> str:
    rel = (args.get("path") or "").strip()
    if not rel:
        raise ValueError("get_note requires a 'path'.")
    # The only access control: refuse any path that is not already an indexed note.
    # This blocks path traversal (../../.env is not an indexed note) and guarantees
    # the note exists — no filesystem probing on attacker-controlled input.
    if not con.execute("SELECT 1 FROM files WHERE path = ?", (rel,)).fetchone():
        raise ValueError(f"Unknown note {rel!r}. Use a path returned by search.")
    note = vault / rel
    if not note.exists():
        raise ValueError(f"Note {rel!r} is indexed but missing on disk; re-run index.")
    lines = note.read_text(encoding="utf-8", errors="replace").splitlines()
    start, end = args.get("start_line"), args.get("end_line")
    if start is not None or end is not None:
        s = max(1, int(start or 1))
        e = min(len(lines), int(end or len(lines)))
        body, header = "\n".join(lines[s - 1:e]), f"{rel}:{s}-{e}"
    else:
        body, header = "\n".join(lines), f"{rel} (lines 1-{len(lines)})"
    if len(body) > MCP_NOTE_CHAR_CAP:
        body = body[:MCP_NOTE_CHAR_CAP] + (
            f"\n… [truncated at {MCP_NOTE_CHAR_CAP} chars; pass start_line/end_line to read a range]"
        )
    return f"{header}\n\n{body}"


def _mcp_result(rid, result: dict) -> dict:
    return {"jsonrpc": "2.0", "id": rid, "result": result}


def _mcp_error(rid, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}}


def mcp_handle(request, con: sqlite3.Connection, vault: Path):
    """Dispatch one JSON-RPC message. Returns a response dict, or None for a
    notification (which gets no reply). Pure apart from DB/vault reads, so it is
    unit-testable without real pipes or a relay."""
    if not isinstance(request, dict) or request.get("jsonrpc") != "2.0":
        rid = request.get("id") if isinstance(request, dict) else None
        return _mcp_error(rid, -32600, "Invalid Request")
    rid = request.get("id")
    method = request.get("method")
    if method == "initialize":
        # Echo the client's protocol version when present: the tools subset we use
        # is stable across recent versions, so honoring the request (per the spec)
        # is more compatible than forcing our own.
        version = (request.get("params") or {}).get("protocolVersion") or MCP_PROTOCOL_VERSION
        return _mcp_result(rid, {
            "protocolVersion": version,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": MCP_SERVER_INFO,
            "instructions": MCP_INSTRUCTIONS,
        })
    if method == "ping":
        return _mcp_result(rid, {})
    if method == "tools/list":
        return _mcp_result(rid, {"tools": mcp_tools()})
    if method == "tools/call":
        params = request.get("params") or {}
        name = params.get("name")
        tools = {"search": mcp_search_tool, "get_note": mcp_get_note_tool}
        if name not in tools:
            return _mcp_error(rid, -32602, f"Unknown tool: {name!r}")
        try:
            text = tools[name](con, vault, params.get("arguments") or {})
        except (SystemExit, Exception) as exc:
            # A failed embed call, stale index, or rejected path is a tool-execution
            # error: return it in the result (isError) so the agent sees it and the
            # server keeps running, rather than a protocol error that ends the call.
            return _mcp_result(rid, {"content": [{"type": "text", "text": f"Error: {exc}"}], "isError": True})
        return _mcp_result(rid, {"content": [{"type": "text", "text": text}], "isError": False})
    if rid is None:
        return None  # unknown notification (e.g. notifications/*): ignore silently
    return _mcp_error(rid, -32601, f"Method not found: {method}")


def mcp_serve(vault: Path, db: Path):
    """Run the stdio MCP server: one JSON-RPC message per line on stdin/stdout.
    stdout carries protocol messages only (status goes to stderr) because a single
    stray byte there corrupts the message stream and breaks the client."""
    con = connect(db)
    print(f"vault-rag MCP server ready (db={db})", file=sys.stderr)

    def write(message: dict):
        sys.stdout.write(json.dumps(message) + "\n")
        sys.stdout.flush()

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError:
            write(_mcp_error(None, -32700, "Parse error"))
            continue
        try:
            response = mcp_handle(request, con, vault)
        except Exception as exc:  # last-resort guard: one bad turn must not kill the server
            rid = request.get("id") if isinstance(request, dict) else None
            response = _mcp_error(rid, -32603, f"Internal error: {exc}")
        if response is not None:
            write(response)


# ---- Scheduled indexing -----------------------------------------------------
# `index` is incremental but manual; this installs a daily job that runs it so the
# vault stays fresh without a file watcher. The wrapper script (scripts/daily-
# index.sh) handles locking and logging; this command only installs the schedule.
SCHEDULE_LABEL = "com.vault-rag.daily-index"


def parse_hhmm(value: str) -> tuple[int, int]:
    match = re.fullmatch(r"([01]?\d|2[0-3]):([0-5]\d)", value.strip())
    if not match:
        raise SystemExit(f"Invalid --time {value!r}; use 24-hour HH:MM, e.g. 23:00.")
    return int(match.group(1)), int(match.group(2))


def schedule_script() -> Path:
    return Path(__file__).with_name("scripts") / "daily-index.sh"


def launchd_plist(script: Path, hour: int, minute: int) -> str:
    """A launchd LaunchAgent plist that runs the daily-index script at HH:MM."""
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" '
        '"http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
        '<plist version="1.0">\n<dict>\n'
        f"  <key>Label</key><string>{SCHEDULE_LABEL}</string>\n"
        "  <key>ProgramArguments</key>\n"
        f"  <array><string>/bin/bash</string><string>{script}</string></array>\n"
        "  <key>StartCalendarInterval</key>\n"
        f"  <dict><key>Hour</key><integer>{hour}</integer>"
        f"<key>Minute</key><integer>{minute}</integer></dict>\n"
        "</dict>\n</plist>\n"
    )


def cron_line(script: Path, hour: int, minute: int) -> str:
    return f"{minute} {hour} * * * {script}"


def run_schedule(when: str, uninstall: bool, dry_run: bool):
    """Install (or remove) a daily job that runs `rag.py index`, printing every
    file and command it creates. Uses launchd on macOS; on other platforms it
    prints a cron line to install by hand (never touching the user's crontab)."""
    script = schedule_script()
    if sys.platform != "darwin":
        hour, minute = parse_hhmm(when)
        line = cron_line(script, hour, minute)
        print(f"On this platform, add a cron entry to run the daily index at {when}:\n")
        print(f"  {line}\n")
        print("Install it with:")
        print(f"  (crontab -l 2>/dev/null; echo '{line}') | crontab -\n")
        print(f"The wrapper is self-contained: {script}")
        return

    plist_path = Path.home() / "Library" / "LaunchAgents" / f"{SCHEDULE_LABEL}.plist"
    if uninstall:
        if dry_run:
            print("DRY RUN — would remove the scheduled daily index:")
            print(f"  launchctl unload -w {plist_path}")
            print(f"  rm {plist_path}")
            return
        subprocess.run(["launchctl", "unload", "-w", str(plist_path)], capture_output=True)
        existed = plist_path.exists()
        plist_path.unlink(missing_ok=True)
        print(f"Removed scheduled daily index ({SCHEDULE_LABEL}).")
        print(f"  {'deleted' if existed else 'no plist at'}: {plist_path}")
        return

    hour, minute = parse_hhmm(when)
    content = launchd_plist(script, hour, minute)
    if dry_run:
        print(f"DRY RUN — would schedule the daily index at {when} (macOS launchd):\n")
        print(f"Would write {plist_path}:\n\n{content}")
        print(f"Would run:\n  launchctl unload -w {plist_path}\n  launchctl load -w {plist_path}")
        return

    script.chmod(0o755)
    plist_path.parent.mkdir(parents=True, exist_ok=True)
    plist_path.write_text(content, encoding="utf-8")
    subprocess.run(["launchctl", "unload", "-w", str(plist_path)], capture_output=True)
    loaded = subprocess.run(
        ["launchctl", "load", "-w", str(plist_path)], capture_output=True, text=True
    )
    print(f"Scheduled the daily index at {when} (macOS launchd).\n")
    print("Created / added:")
    print(f"  plist:  {plist_path}")
    print(f"  runs:   /bin/bash {script}")
    print(f"  loaded: launchctl load -w {plist_path}")
    if loaded.returncode:
        print(f"  warning: launchctl load exited {loaded.returncode}: {loaded.stderr.strip()}")
    print("\nLogs:      $XDG_STATE_HOME/vault-rag/logs (default ~/.local/state/vault-rag/logs)")
    print("Uninstall: python rag.py schedule --uninstall")


def main():
    parser = argparse.ArgumentParser(description="Tiny local RAG for the Obsidian vault.")
    parser.add_argument("--vault", type=Path, default=DEFAULT_VAULT)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    sub = parser.add_subparsers(dest="cmd", required=True)
    idx = sub.add_parser("index")
    idx.add_argument(
        "--force",
        action="store_true",
        help="Re-chunk and re-embed every note, ignoring stored file hashes.",
    )
    q = sub.add_parser("ask")
    q.add_argument("question", nargs="+")
    q.add_argument("--limit", type=int, default=6)
    q.add_argument("--candidates", type=int, default=DEFAULT_CANDIDATES)
    q.add_argument("--path", help="SQL-LIKE relative path filter, for example 'Tricks/%%'")
    q.add_argument("--folder", help="Exact relative folder filter, for example 'Tricks'")
    q.add_argument(
        "--tag",
        action="append",
        help="Obsidian tag filter, with or without #. Repeatable; a chunk matches if it has ANY of the tags (OR).",
    )
    q.add_argument("--search", choices=["hybrid", "vector", "keyword"], default="hybrid")
    q.add_argument("--since", help="Only chunks modified since, e.g. 30d, 2w, 12h, or 2026-01-31.")
    chat_cmd = sub.add_parser("chat")
    chat_cmd.add_argument("--limit", type=int, default=6)
    chat_cmd.add_argument("--candidates", type=int, default=DEFAULT_CANDIDATES)
    chat_cmd.add_argument("--path", help="SQL-LIKE relative path filter, for example 'Tricks/%%'")
    chat_cmd.add_argument("--folder", help="Exact relative folder filter, for example 'Tricks'")
    chat_cmd.add_argument(
        "--tag",
        action="append",
        help="Obsidian tag filter, with or without #. Repeatable; a chunk matches if it has ANY of the tags (OR).",
    )
    chat_cmd.add_argument("--search", choices=["hybrid", "vector", "keyword"], default="hybrid")
    chat_cmd.add_argument("--since", help="Only chunks modified since, e.g. 30d, 2w, 12h, or 2026-01-31.")
    se = sub.add_parser("search")
    se.add_argument("query", nargs="+")
    se.add_argument("--limit", type=int, default=6)
    se.add_argument("--candidates", type=int, default=DEFAULT_CANDIDATES)
    se.add_argument("--path", help="SQL-LIKE relative path filter, for example 'Tricks/%%'")
    se.add_argument("--folder", help="Exact relative folder filter, for example 'Tricks'")
    se.add_argument(
        "--tag",
        action="append",
        help="Obsidian tag filter, with or without #. Repeatable; a chunk matches if it has ANY of the tags (OR).",
    )
    se.add_argument("--search", choices=["hybrid", "vector", "keyword"], default="hybrid")
    se.add_argument("--since", help="Only chunks modified since, e.g. 30d, 2w, 12h, or 2026-01-31.")
    logs = sub.add_parser("logs")
    logs.add_argument("--limit", type=int, default=20)
    logs.add_argument("--id", type=int, help="Dump one stored query and its retrieved chunks.")
    ev = sub.add_parser("eval")
    ev.add_argument("--file", type=Path, default=DEFAULT_EVALS)
    ev.add_argument("--limit", type=int, default=6)
    ev.add_argument("--candidates", type=int, default=DEFAULT_CANDIDATES)
    ev.add_argument("--search", choices=["hybrid", "vector", "keyword"], default="hybrid")
    ev.add_argument(
        "--compare",
        action="store_true",
        help="Score hybrid, vector, and keyword modes side by side.",
    )
    sub.add_parser("mcp")
    sched = sub.add_parser("schedule")
    sched.add_argument("--time", default="23:00", help="Daily run time, 24-hour HH:MM (default 23:00).")
    sched.add_argument("--uninstall", action="store_true", help="Remove the scheduled job instead of installing it.")
    sched.add_argument("--dry-run", action="store_true", help="Print what would be created/removed without changing anything.")
    sub.add_parser("selftest")
    args = parser.parse_args()

    if args.cmd == "index":
        changed, embedded, vec_rows = index(args.vault, args.db, args.force)
        count = connect(args.db).execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        print(
            f"indexed {changed} changed files, embedded {embedded} chunks, "
            f"rebuilt {vec_rows} sqlite-vec rows, {count} chunks in {args.db}"
        )
    elif args.cmd == "ask":
        on_delta = stream_printer() if stream_enabled() else None
        answer, matches = ask(
            args.db,
            " ".join(args.question),
            args.limit,
            cli_filters(args),
            args.search,
            args.candidates,
            on_delta=on_delta,
        )
        if on_delta:
            print(f"\n\n{sources_markdown(matches)}")
        else:
            print_markdown(f"{answer}\n\n{sources_markdown(matches)}")
    elif args.cmd == "chat":
        chat_loop(
            args.db,
            args.limit,
            cli_filters(args),
            args.search,
            args.candidates,
        )
    elif args.cmd == "search":
        matches = search(
            args.db,
            " ".join(args.query),
            args.limit,
            cli_filters(args),
            args.search,
            args.candidates,
        )
        print(format_search_results(matches))
    elif args.cmd == "logs":
        if args.id is not None:
            detail = query_detail(args.db, args.id)
            if detail is None:
                raise SystemExit(f"No query with id {args.id}")
            print(format_query_detail(*detail))
        else:
            for qid, created_at, latency_ms, mode, question in recent_logs(args.db, args.limit):
                print(f"{qid}\t{created_at}\t{latency_ms}ms\t{mode}\t{question}")
    elif args.cmd == "eval":
        run_eval(args.db, args.file, args.limit, args.search, args.candidates, args.compare)
    elif args.cmd == "mcp":
        mcp_serve(args.vault, args.db)
    elif args.cmd == "schedule":
        run_schedule(args.time, args.uninstall, args.dry_run)
    elif args.cmd == "selftest":
        selftest()
        print("ok")


if __name__ == "__main__":
    main()
