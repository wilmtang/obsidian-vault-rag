#!/usr/bin/env bash
# Copyright (C) 2026 wilmtang <wilm.tang@outlook.com>
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Self-contained retrieval benchmark. Indexes the synthetic fixture vault
# (evals/fixtures/vault) into a throwaway database and scores the fixture
# question set with hit-rate@k and MRR across all three retrieval modes.
#
# It never touches your real vault or index: --vault and --db are overridden to
# the fixtures and a temp file, so RAG_VAULT / RAG_DB in your .env are ignored.
# Only RAG_BASE_URL / RAG_API_KEY (the embedding endpoint) are used.
#
# Usage:  ./evals/run_fixture_eval.sh          # k=3
#         K=6 ./evals/run_fixture_eval.sh      # override top-k
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(dirname "$here")"
vault="$here/fixtures/vault"
questions="$here/fixtures/questions.jsonl"
db="$(mktemp -t vault-rag-fixture.XXXXXX.sqlite3)"
k="${K:-3}"
py="${PYTHON:-${repo}/.venv/bin/python}"
[ -x "$py" ] || py="python"

cleanup() { rm -f "$db" "$db-wal" "$db-shm"; }
trap cleanup EXIT

echo "== indexing fixture vault ($(ls "$vault"/*.md | wc -l | tr -d ' ') notes) =="
"$py" "$repo/rag.py" --vault "$vault" --db "$db" index

echo
echo "== retrieval metrics (top-k=$k, n=$(grep -c . "$questions") questions) =="
"$py" "$repo/rag.py" --db "$db" eval --file "$questions" --limit "$k" --compare
