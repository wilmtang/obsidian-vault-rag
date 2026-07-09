# Copyright (C) 2026 wilmtang <wilm.tang@outlook.com>
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Query-trace logging and output formatting for search/logs."""

import sqlite3
from pathlib import Path

from vault_rag.config import CHAT_MODEL, EMBED_MODEL
from vault_rag.db import connect


def snippet(text: str, width: int = 160) -> str:
    """One-line preview of a chunk: whitespace collapsed and truncated."""
    collapsed = " ".join((text or "").split())
    return collapsed if len(collapsed) <= width else collapsed[: width - 1] + "…"


def _fmt_num(value, spec: str) -> str:
    return format(value, spec) if isinstance(value, (int, float)) else "-"


def format_citation(match: dict) -> str:
    """Source location for one match: a ``path:start-end`` line range for a normal
    Markdown chunk, ``note.md:line (image: file.png)`` for OCR of an embedded
    image, or ``note.md:line (pdf: file.pdf p.N)`` for a PDF page — its
    ``image_path`` carries the page as an Obsidian-style ``#page=N`` anchor. The
    line is always the reference's line in the note."""
    image = match.get("image_path")
    if image:
        name, _, anchor = Path(image).name.partition("#")
        if anchor.startswith("page="):
            return f"{match['path']}:{match['start_line']} (pdf: {name} p.{anchor[5:]})"
        return f"{match['path']}:{match['start_line']} (image: {name})"
    return f"{match['path']}:{match['start_line']}-{match['end_line']}"


def _heading_suffix(match: dict, sep: str) -> str:
    """Trailing ``{sep}{heading}`` for a match, suppressed for image chunks whose
    heading is just the filename the citation already shows."""
    if match.get("image_path") or not match.get("heading"):
        return ""
    return f"{sep}{match['heading']}"


def format_search_results(matches: list[dict]) -> str:
    """Render `search` output: one header line per match plus a snippet, no LLM."""
    if not matches:
        return "No chunks matched."
    lines = []
    for rank, m in enumerate(matches, 1):
        lines.append(
            f"{rank}\t{_fmt_num(m.get('score'), '.3f')}\t{m.get('source', '')}\t"
            f"{format_citation(m)}{_heading_suffix(m, '  ')}"
        )
        lines.append(f"\t{snippet(m.get('text', ''))}")
    return "\n".join(lines)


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
               distance, score, source, image_path)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                match.get("image_path"),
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
        SELECT rank, chunk_id, path, heading, start_line, end_line, distance, score,
               source, image_path
        FROM query_matches WHERE query_id = ? ORDER BY rank
        """,
        (query_id,),
    ).fetchall()
    return row, matches


def format_query_detail(row, matches) -> str:
    """Render `logs --id N`: the stored query plus the chunks it retrieved."""
    (
        qid,
        created_at,
        question,
        retrieval_question,
        limit_n,
        candidate_n,
        search_mode,
        chat_model,
        embed_model,
        latency_ms,
        answer,
    ) = row
    lines = [
        f"query {qid}\t{created_at}\t{latency_ms}ms\tmode={search_mode or ''}",
        f"question:  {question}",
    ]
    if retrieval_question and retrieval_question != question:
        lines.append(f"retrieval: {retrieval_question}")
    lines.append(f"limit={limit_n} candidates={candidate_n} chat={chat_model} embed={embed_model}")
    lines.append(f"matches ({len(matches)}):")
    for rank, chunk_id, path, heading, start_line, end_line, distance, score, source, image_path in matches:
        m = {
            "path": path,
            "heading": heading,
            "start_line": start_line,
            "end_line": end_line,
            "image_path": image_path,
        }
        lines.append(
            f"  [{rank}] {source or ''}\tdist={_fmt_num(distance, '.4f')} "
            f"score={_fmt_num(score, '.3f')}\t{format_citation(m)}{_heading_suffix(m, '  ')}"
        )
    lines.append("")
    lines.append("answer:")
    lines.append(answer)
    return "\n".join(lines)
