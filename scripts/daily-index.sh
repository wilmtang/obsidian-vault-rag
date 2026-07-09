#!/usr/bin/env bash
# Copyright (C) 2026 wilmtang <wilm.tang@outlook.com>
# SPDX-License-Identifier: AGPL-3.0-or-later
set -euo pipefail

# Daily wrapper for the vault RAG indexer. The indexer itself decides what
# changed; this script handles scheduling glue (locking and logging) and turns
# OCR + PDF ingestion on for the scheduled run so images and referenced PDFs are
# kept searchable without anyone remembering to set the flags. It is
# self-contained: RAG_DIR defaults to the repo this script lives in, so a
# scheduler can invoke it by absolute path from any working directory.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RAG_DIR="${RAG_DIR:-$(dirname "$SCRIPT_DIR")}"
PYTHON="${PYTHON:-$RAG_DIR/.venv/bin/python}"

# The scheduler invokes us with a bare environment, so `.env` is not exported
# here — only the Python side reads it. Mirror config.py: pull RAG_LOG_DIR from
# the repo `.env` unless it is already exported (an exported value wins).
ENV_FILE="$RAG_DIR/.env"
if [[ -z "${RAG_LOG_DIR:-}" && -f "$ENV_FILE" ]]; then
  RAG_LOG_DIR="$(sed -n 's/^[[:space:]]*RAG_LOG_DIR[[:space:]]*=[[:space:]]*//p' "$ENV_FILE" | tail -n1)"
  RAG_LOG_DIR="${RAG_LOG_DIR%[[:space:]]}"        # trailing whitespace
  RAG_LOG_DIR="${RAG_LOG_DIR%\"}"; RAG_LOG_DIR="${RAG_LOG_DIR#\"}"  # surrounding "
  RAG_LOG_DIR="${RAG_LOG_DIR%\'}"; RAG_LOG_DIR="${RAG_LOG_DIR#\'}"  # surrounding '
fi

LOG_DIR="${RAG_LOG_DIR:-${XDG_STATE_HOME:-$HOME/.local/state}/vault-rag/logs}"
LOG_DIR="${LOG_DIR/#\~\//$HOME/}"  # a ~ from a variable value is not auto-expanded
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

  # OCR + PDF are on for the scheduled index. The Apple Vision OCR engine ships in
  # the venv (the ocrmac dependency), but PDF text extraction (poppler) and the
  # tesseract OCR fallback are system binaries pip cannot provide, so install them
  # once via Homebrew if missing. launchd hands us a minimal PATH, so surface the
  # usual Homebrew bin dirs first; the whole step is best-effort — a brew hiccup
  # must never block the nightly index.
  for brew_bin in /opt/homebrew/bin /usr/local/bin; do
    [[ -d "$brew_bin" && ":$PATH:" != *":$brew_bin:"* ]] && PATH="$brew_bin:$PATH"
  done
  export PATH
  if command -v brew >/dev/null 2>&1; then
    missing=()
    command -v pdftotext >/dev/null 2>&1 || missing+=(poppler)
    command -v tesseract >/dev/null 2>&1 || missing+=(tesseract)
    if (( ${#missing[@]} )); then
      echo "installing OCR/PDF system deps via brew: ${missing[*]}"
      brew install "${missing[@]}" || echo "warning: brew install ${missing[*]} failed; continuing" >&2
    fi
  fi
  export RAG_OCR="${RAG_OCR:-1}"
  # Only enable PDF ingestion when poppler is actually present: RAG_OCR_PDF=1
  # without pdftotext/pdftoppm aborts the whole index (pdf.require_poppler is fatal
  # by design), so a missing binary degrades to OCR-only instead of failing.
  if command -v pdftotext >/dev/null 2>&1 && command -v pdftoppm >/dev/null 2>&1; then
    export RAG_OCR_PDF="${RAG_OCR_PDF:-1}"
  else
    echo "poppler (pdftotext/pdftoppm) not found; indexing with OCR only, PDF off" >&2
  fi

  "$PYTHON" rag.py index
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] finished vault RAG daily index"
} >>"$LOG_FILE" 2>&1
