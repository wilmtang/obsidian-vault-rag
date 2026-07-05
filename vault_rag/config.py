# Copyright (C) 2026 wilmtang <wilm.tang@outlook.com>
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Configuration: environment/.env loading and endpoint resolution."""

import os
from pathlib import Path


# ---- Configuration ---------------------------------------------------------
# Everything configurable is read from the environment, with a repo-local `.env`
# as the fallback source (see `.env.example`). That keeps the tool portable:
# another user points `RAG_VAULT` at their own vault and the `RAG_*_BASE_URL` /
# `*_API_KEY` variables at their own provider without touching code. Repo-local
# paths resolve against the repo root (the package's parent), not the working
# directory, so scheduled jobs and MCP clients work regardless of where they are
# launched.
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV = REPO_ROOT / ".env"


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
DEFAULT_DB = Path(os.environ.get("RAG_DB") or REPO_ROOT / "vault-rag.sqlite3").expanduser()
# Retrieval eval set (RAG_EVALS).
DEFAULT_EVALS = Path(
    os.environ.get("RAG_EVALS") or REPO_ROOT / "evals" / "questions.jsonl"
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
        os.environ,
        ("RAG_EMBED_BASE_URL",) + SHARED_URL_VARS,
        ("RAG_EMBED_API_KEY",) + SHARED_KEY_VARS,
        "embedding",
    )


def chat_config() -> tuple[str, str]:
    """Base URL and key for the chat-completions endpoint."""
    return resolve_endpoint(
        os.environ,
        ("RAG_CHAT_BASE_URL",) + SHARED_URL_VARS,
        ("RAG_CHAT_API_KEY",) + SHARED_KEY_VARS,
        "chat",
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
