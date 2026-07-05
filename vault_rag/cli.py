# Copyright (C) 2026 wilmtang <wilm.tang@outlook.com>
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Argument parsing and command dispatch."""

import argparse
from pathlib import Path

from vault_rag.config import DEFAULT_CANDIDATES, DEFAULT_DB, DEFAULT_EVALS, DEFAULT_VAULT
from vault_rag.db import connect
from vault_rag.relay import stream_enabled
from vault_rag.retrieval import search
from vault_rag.index import index
from vault_rag.logs import format_query_detail, format_search_results, query_detail, recent_logs
from vault_rag.generate import (
    ask,
    chat_loop,
    cli_filters,
    print_markdown,
    sources_markdown,
    stream_printer,
)
from vault_rag.evals import run_eval
from vault_rag.mcp_server import mcp_serve
from vault_rag.schedule import run_schedule
from vault_rag.selftest import selftest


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
    chat_cmd.add_argument(
        "--since", help="Only chunks modified since, e.g. 30d, 2w, 12h, or 2026-01-31."
    )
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
    sched.add_argument(
        "--time", default="23:00", help="Daily run time, 24-hour HH:MM (default 23:00)."
    )
    sched.add_argument(
        "--uninstall",
        action="store_true",
        help="Remove the scheduled job instead of installing it.",
    )
    sched.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be created/removed without changing anything.",
    )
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
