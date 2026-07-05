# Copyright (C) 2026 wilmtang <wilm.tang@outlook.com>
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Answer generation: chat prompt, ask/chat REPL, streamed output."""

import re
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

from vault_rag.config import CHAT_MODEL, DEFAULT_CANDIDATES, chat_config
from vault_rag.text import keyword_terms
from vault_rag.db import connect
from vault_rag.relay import post_json, post_stream, stream_enabled
from vault_rag.retrieval import no_match_message, parse_since, search_con
from vault_rag.logs import log_query


def format_context(matches: list[dict]) -> str:
    # Numbered context makes citations cheap: the model can cite [1], [2], etc.
    return "\n\n".join(
        f"[{i}] {m['path']}:{m['start_line']}-{m['end_line']}\n{m['text']}"
        for i, m in enumerate(matches, 1)
    )


# Referential words that signal the question leans on the prior turn ("what is
# its complexity?") rather than introducing a fresh topic.
FOLLOWUP_PRONOUNS = {
    "it",
    "its",
    "they",
    "them",
    "their",
    "theirs",
    "this",
    "that",
    "these",
    "those",
    "he",
    "she",
    "his",
    "her",
    "hers",
    "one",
    "ones",
    "there",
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
