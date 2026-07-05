# Copyright (C) 2026 wilmtang <wilm.tang@outlook.com>
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Hand-rolled stdio MCP server exposing search and get_note tools."""

import json
import sqlite3
import sys
from pathlib import Path

from vault_rag.config import DEFAULT_CANDIDATES
from vault_rag.db import connect
from vault_rag.retrieval import no_match_message, parse_since, search_con
from vault_rag.logs import _fmt_num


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
        "path": {
            "type": "string",
            "description": "SQL-LIKE relative path filter, e.g. 'Tricks/%'.",
        },
        "folder": {"type": "string", "description": "Exact relative folder filter, e.g. 'Tricks'."},
        "tag": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Obsidian tags with or without #; a chunk matches any of them (OR).",
        },
        "since": {
            "type": "string",
            "description": "Only notes modified since, e.g. '30d', '2w', '12h', or '2026-01-31'.",
        },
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
                    "limit": {
                        "type": "integer",
                        "description": "Max chunks to return (default 6).",
                    },
                    "candidates": {
                        "type": "integer",
                        "description": "First-stage pool size before reranking (default 30).",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["hybrid", "vector", "keyword"],
                        "description": "Retrieval mode (default hybrid).",
                    },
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
                    "path": {
                        "type": "string",
                        "description": "Relative note path exactly as returned by search, e.g. 'coding-problems.md'.",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "1-based first line to return (optional).",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "1-based last line to return (optional).",
                    },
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
        body, header = "\n".join(lines[s - 1 : e]), f"{rel}:{s}-{e}"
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
        return _mcp_result(
            rid,
            {
                "protocolVersion": version,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": MCP_SERVER_INFO,
                "instructions": MCP_INSTRUCTIONS,
            },
        )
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
            return _mcp_result(
                rid, {"content": [{"type": "text", "text": f"Error: {exc}"}], "isError": True}
            )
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
