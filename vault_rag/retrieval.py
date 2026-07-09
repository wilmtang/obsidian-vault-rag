# Copyright (C) 2026 wilmtang <wilm.tang@outlook.com>
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Search: vector + keyword retrieval, filters, reranking, link boost."""

import datetime
import math
import os
import re
import sqlite3
import time
from pathlib import Path

from vault_rag.config import DEFAULT_CANDIDATES
from vault_rag.text import decode_tags, fts_query, keyword_terms
from vault_rag.db import connect, ensure_vec
from vault_rag.relay import embed_texts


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
               c.folder, c.filename, c.tags, c.modified_at, c.image_path, v.distance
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
            "image_path": row[10],
            "distance": row[11],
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
        return "No chunks matched your filters (--path / --folder / --tag). Loosen or remove them."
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
        raise SystemExit(f"Invalid --since value: {value!r}. Use e.g. 30d, 2w, 12h, or 2026-01-31.")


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
               c.folder, c.filename, c.tags, c.modified_at, c.image_path, hits.bm25_score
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
            "image_path": row[10],
            "score": row[11],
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


def apply_link_boost(
    con: sqlite3.Connection, matches: list[dict], seed: int = LINK_SEED
) -> list[dict]:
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


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0
