#!/usr/bin/env bash
# Copyright (C) 2026 wilmtang <wilm.tang@outlook.com>
# SPDX-License-Identifier: AGPL-3.0-or-later
set -euo pipefail

# Daily wrapper for the vault RAG indexer. The indexer itself decides what
# changed; this script handles scheduling glue (locking and logging) and turns
# OCR + PDF ingestion on by default for the scheduled run so images and
# referenced PDFs stay searchable — while honoring an explicit RAG_OCR /
# RAG_OCR_PDF opt-out from `.env` or the environment (see the resolution below).
# It is self-contained: RAG_DIR defaults to the repo this script lives in, so a
# scheduler can invoke it by absolute path from any working directory.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RAG_DIR="${RAG_DIR:-$(dirname "$SCRIPT_DIR")}"
PYTHON="${PYTHON:-$RAG_DIR/.venv/bin/python}"

# The scheduler invokes us with a bare environment, so `.env` is not exported
# here — only the Python side reads it. For the few variables this wrapper acts on
# we mirror config.py precedence: an exported value wins, else the repo `.env`
# value, else a built-in default.
ENV_FILE="$RAG_DIR/.env"

# env_file_get KEY: echo the last `KEY=value` from `.env`, surrounding quotes and
# trailing whitespace stripped; empty output if the file or key is absent. Matches
# config.py's .env parsing (last assignment wins, quotes optional).
env_file_get() {
  local key="$1" value
  [[ -f "$ENV_FILE" ]] || return 0
  value="$(sed -n "s/^[[:space:]]*${key}[[:space:]]*=[[:space:]]*//p" "$ENV_FILE" | tail -n1)"
  value="${value%[[:space:]]}"                      # trailing whitespace
  value="${value%\"}"; value="${value#\"}"          # surrounding "
  value="${value%\'}"; value="${value#\'}"          # surrounding '
  printf '%s' "$value"
}

# is_truthy VALUE: mirror vault_rag.ocr.ocr_enabled — false for empty/0/false/no/off.
is_truthy() {
  case "$(printf '%s' "${1:-}" | tr '[:upper:]' '[:lower:]' | tr -d '[:space:]')" in
    ''|0|false|no|off) return 1 ;;
    *) return 0 ;;
  esac
}

RAG_LOG_DIR="${RAG_LOG_DIR:-$(env_file_get RAG_LOG_DIR)}"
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

  # OCR + PDF default on for the scheduled index (resolved below). The Apple Vision
  # OCR engine ships in the venv (the ocrmac dependency), but PDF text extraction
  # (poppler) and the tesseract OCR fallback are system binaries pip cannot
  # provide, so install them once via Homebrew if missing. launchd hands us a
  # minimal PATH, so surface the usual Homebrew bin dirs first; the whole step is
  # best-effort — a brew hiccup must never block the nightly index.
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

  # Resolve the OCR + PDF toggles honoring .env the same way config.py does
  # (exported wins, else .env, else default on), then gate each on what is actually
  # available so a missing engine or poppler degrades gracefully instead of
  # aborting the run — resolve_engine and require_poppler are fatal by design, and
  # the gate must override even an explicit opt-in that cannot be satisfied.
  RAG_OCR="${RAG_OCR:-$(env_file_get RAG_OCR)}"
  RAG_OCR="${RAG_OCR:-1}"
  if is_truthy "$RAG_OCR" && ! "$PYTHON" -c \
      "import vault_rag.config; from vault_rag.ocr import resolve_engine; resolve_engine()" \
      >/dev/null 2>&1; then
    echo "no local OCR engine available; indexing without OCR" >&2
    RAG_OCR=0
  fi
  export RAG_OCR

  RAG_OCR_PDF="${RAG_OCR_PDF:-$(env_file_get RAG_OCR_PDF)}"
  RAG_OCR_PDF="${RAG_OCR_PDF:-1}"
  if is_truthy "$RAG_OCR_PDF"; then
    if ! is_truthy "$RAG_OCR"; then
      RAG_OCR_PDF=0  # PDF rides on the OCR engine; nothing to do with OCR off
    elif ! command -v pdftotext >/dev/null 2>&1 || ! command -v pdftoppm >/dev/null 2>&1; then
      echo "poppler (pdftotext/pdftoppm) not found; indexing with OCR only, PDF off" >&2
      RAG_OCR_PDF=0
    fi
  fi
  export RAG_OCR_PDF

  "$PYTHON" rag.py index
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] finished vault RAG daily index"
} >>"$LOG_FILE" 2>&1
