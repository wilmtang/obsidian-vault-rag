#!/usr/bin/env bash
# Copyright (C) 2026 wilmtang <wilm.tang@outlook.com>
# SPDX-License-Identifier: AGPL-3.0-or-later
set -euo pipefail

# Daily wrapper for the vault RAG indexer. The indexer itself decides what
# changed; this script only handles scheduling glue (locking and logging). It is
# self-contained: RAG_DIR defaults to the repo this script lives in, so a
# scheduler can invoke it by absolute path from any working directory.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RAG_DIR="${RAG_DIR:-$(dirname "$SCRIPT_DIR")}"
PYTHON="${PYTHON:-$RAG_DIR/.venv/bin/python}"
LOG_DIR="${RAG_LOG_DIR:-${XDG_STATE_HOME:-$HOME/.local/state}/vault-rag/logs}"
LOCK_DIR="${TMPDIR:-/tmp}/vault-rag-index.lock"
LOG_FILE="$LOG_DIR/index_$(date +'%Y-%m-%d_%H-%M-%S').log"

mkdir -p "$LOG_DIR"

# The scheduler can start a new run while a slow previous index is still active.
# A mkdir lock is enough here: it is atomic and cleaned up by the trap.
if ! mkdir "$LOCK_DIR" 2>/dev/null; then
  echo "Another vault RAG index run is active: $LOCK_DIR" >>"$LOG_FILE"
  exit 0
fi
trap 'rm -rf "$LOCK_DIR"' EXIT

{
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] starting vault RAG daily index"
  cd "$RAG_DIR"
  if [[ ! -x "$PYTHON" ]]; then
    echo "Python venv not found or not executable: $PYTHON" >&2
    exit 1
  fi
  "$PYTHON" rag.py index
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] finished vault RAG daily index"
} >>"$LOG_FILE" 2>&1
