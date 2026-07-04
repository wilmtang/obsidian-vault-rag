# Fix Plan — obsidian-vault-rag

Date: 2026-07-02. Based on a review of `rag.py` at commit `b8b4124` (main).

Priority meaning:

- **P0** — behavior is wrong today (bad chunks, dangling citations, crashes).
- **P1** — cheap correctness, docs, and operational wins.
- **P2** — retrieval quality. Every item here must be validated against the eval
  set, so P2-1 (grow the evals) comes first.
- **P3** — optional, bigger-ticket. Only if the repo's ambitions grow.

Effort: **S** < 30 min, **M** ≈ 1–2 h, **L** > 2 h.

---

## Decisions needed during review

- **D1 (P0-2):** Should the `Template` folder be excluded from indexing along
  with dot-directories? Template boilerplate can match real queries.
- **D2 (P1-1):** `--tag` today is OR across repeated flags but the help text
  says "Required". Keep OR and fix the docs (recommended), or implement AND?
- **D3 (P2-5):** Chat follow-up retrieval: deterministic heuristic (recommended
  first step) or an extra LLM query-rewrite call (better, adds latency/cost)?
- **D4 (P3-3):** MCP server: hand-rolled stdio JSON-RPC (zero new deps, more
  code) or the official `mcp` SDK (new dependency)?
- **D5 (P0-1):** Fixing the chunker changes chunk boundaries, which forces a
  one-time full re-embed (~1950 chunks ≈ 122 batches). OK to spend that?

---

## P0 — wrong behavior today

### P0-1 · Fence-aware heading detection and tag extraction (M)

- **Problem:** Any line starting with `#` is treated as a heading
  (`rag.py:198-204`), including lines inside fenced code blocks. Shell comments
  in `Recipes/shell-recipes.md` and `#include` / `# comment` lines in
  `coding-problems.md` split chunks and get stored as `heading` metadata. The same
  blindness makes `extract_tags` (`rag.py:394-395`) turn `#include`, `#define`,
  `#fff` into Obsidian tags.
- **Fix:** A heading requires `re.match(r"^#{1,6}\s", line)` AND not being
  inside a fence. Track fence state by toggling on lines whose stripped text
  starts with ``` or `~~~`. Strip fenced regions before running `extract_tags`.
- **Where:** `markdown_chunks`, `extract_tags`, the tag call in `index`
  (`rag.py:230`).
- **Verify:** New selftest cases (a fenced `# comment` does not split a chunk;
  `#include` produces no tag). Then `index --force` (P0-5) and run `eval`.
- **Note:** Requires a forced reindex + full re-embed (see D5).

### P0-2 · Skip hidden directories when indexing (S)

- **Problem:** `Path.rglob("*.md")` descends into dot-directories (verified).
  The vault contains `.obsidian` and a nested `.git`; if Obsidian's
  "move deleted files to vault trash" is ever enabled, deleted notes in
  `.trash/` will silently start answering questions.
- **Fix:** In `index` (`rag.py:216`), skip any relative path with a component
  starting with `.`. Optionally add `RAG_EXCLUDE` (comma-separated folders) —
  and decide D1 (Template folder).
- **Verify:** Selftest with a temp vault containing `.trash/x.md`; real-vault
  chunk count unchanged (no dot-dir `.md` files exist today).

### P0-3 · `ask` must print its sources (S)

- **Problem:** Answers cite `[1]`, `[2]`, but the `ask` path
  (`rag.py:1218-1228`) discards `matches` — only `chat` prints the sources
  footer. Citations dangle unless you dig through `logs`.
- **Fix:** Route `ask` through `answer_with_matches` and print
  `sources_markdown(matches)` after the answer (optionally via
  `print_markdown` for parity with chat).
- **Verify:** `python rag.py ask "..."` output ends with a
  `[n] path:start-end` sources list.

### P0-4 · Chat REPL must survive errors (S)

- **Problem:** `post_json` and `answer_with_matches` raise `SystemExit` on
  relay errors or when filters match nothing; `chat_loop` (`rag.py:906-941`)
  doesn't catch it, so one transient 429 kills the session and loses history.
- **Fix:** Wrap the loop body in `try/except (SystemExit, Exception)`: print
  the error, keep the session and history.
- **Verify:** Point `RAG_BASE_URL` at a dead host inside `chat` — the REPL
  prints an error and keeps accepting input.

### P0-5 · `index --force` flag (S) — enabler

- **Problem:** Chunking-logic changes (P0-1, P2-3, P2-4) are invisible to the
  hash-skip logic in `files`: file text didn't change, so files get skipped
  and stale chunks survive.
- **Fix:** `index --force` ignores stored hashes (or clears `files`) and
  re-chunks everything. Embeddings are then backfilled for new chunk texts.
- **Verify:** `python rag.py index --force` reports all files changed;
  a second plain `index` reports 0.

---

## P1 — cheap correctness, docs, ops

### P1-1 · Filter semantics and error text (S)

- **Problem:** (a) `like()` (`rag.py:371-380`) is case-sensitive while SQL
  `LIKE` — which the README references — is not, so `--path "algorithm%"`
  misses `Algorithms.md`. (b) `--tag` help says "Required" but
  repeated tags are OR'd (`rag.py:390-391`). (c) "No local chunks matched.
  Run `python rag.py index` first." (`rag.py:869`) is misleading when the real
  cause is filters that excluded everything.
- **Fix:** Add `re.IGNORECASE` to `like()`; fix `--tag` help per D2;
  distinguish "index is empty" from "filters matched nothing" in the error.
- **Verify:** Selftest cases for all three.

### P1-2 · README refresh (S)

- **Problem:** README says "the script has two commands" (there are six);
  Limitations still lists "No reranker" while the Reranking section documents
  one; `chat` mode is undocumented; the `queries` schema block omits
  `retrieval_question`.
- **Fix:** Update the commands list, add a Chat section (`/reset`,
  history-aware retrieval), fix Limitations, sync the schema block. Fold in
  P1-5's new commands when they land.
- **Verify:** Proofread against `rag.py main()`.

### P1-3 · certifi dependency + curl token hygiene (S)

- **Problem:** The code prefers `certifi` for TLS but `requirements.txt` only
  has `sqlite-vec`, so the primary path depends on luck. The curl fallback
  passes the Bearer token as an argv (`rag.py:634`), visible in `ps`.
- **Fix:** Add `certifi` to `requirements.txt`. In the fallback, pass the
  Authorization header via a mode-600 temp file (`-H @file`) instead of argv.
- **Verify:** Fresh venv install; `index` works with certifi path; fallback
  still works with certifi uninstalled.

### P1-4 · Retry with backoff on relay calls (S/M)

- **Problem:** A single 429/5xx or timeout kills a whole `index` run
  mid-backfill (progress is committed per batch, but you have to rerun).
- **Fix:** In `post_json` (`rag.py:603`), retry 429/500/502/503/529 and
  timeouts ~3 attempts with exponential backoff (1s, 4s), then fail with the
  existing error.
- **Verify:** Unit-style test with a stubbed failing-then-succeeding response.

### P1-5 · Debugging CLI: `search` subcommand and `logs --id N` (M)

- **Problem:** The README's debugging story ("prove the right evidence was
  retrieved") requires raw `sqlite3` today.
- **Fix:** `rag.py search "q" [--limit --candidates --search --path --folder
  --tag]` prints rank, score, source, `path:start-end`, heading, and a short
  snippet — no LLM call. `rag.py logs --id N` dumps one stored query and its
  `query_matches`.
- **Verify:** Manual runs; selftest for the formatting helpers.

### P1-6 · Progress output during embedding backfill (S)

- **Problem:** A first `index` run is ~120 silent batches over several
  minutes.
- **Fix:** Print `embedded {done}/{total}` per batch (stderr) in
  `embed_pending_chunks` (`rag.py:737-747`).
- **Verify:** Visible during a forced reindex (pairs with P0-1's re-embed).

---

## P2 — retrieval quality (eval-gated; P2-1 first)

### P2-1 · Grow the eval set and add metrics (M) — enabler

- **Problem:** 3 cases with binary any-hit can't tell whether a reranker or
  chunking change helped. The repo's own philosophy calls this the expensive
  mistake.
- **Fix:** Grow `evals/questions.jsonl` to ~20–30 real questions (keep the
  JSONL schema). Report hit-rate@k and MRR; add `eval --compare` to run
  hybrid/vector/keyword in one pass. Every other P2 item must hold or improve
  these numbers.
- **Verify:** Record baseline metrics before any P2 change.

### P2-2 · Rebalance the reranker (M)

- **Problem:** In `rerank_matches` (`rag.py:527-544`) term overlap contributes
  0–1 while first-stage rank contributes ≤ 1/61 ≈ 0.016 — a ~60× imbalance
  that turns the final ordering into a lexical-overlap sort and buries
  semantic-only matches. Also `term in haystack` is substring matching
  ("search" matches "research").
- **Fix:** Word-boundary term matching; normalize the first-stage score to a
  comparable 0–1 scale (e.g., min-max over the candidate pool) and blend
  (start ~50/50); tune weights against P2-1.
- **Verify:** Eval hit-rate/MRR hold or improve.

### P2-3 · Parse and strip YAML frontmatter (M)

- **Problem:** Frontmatter lands in the first chunk's text (polluting its
  embedding) and frontmatter `tags:` never reach the tags column, so `--tag`
  misses them.
- **Fix:** Strip a leading `---` block in `markdown_chunks`; parse a simple
  YAML subset (`tags: [a, b]` and `tags:\n  - a`) — stdlib only, no PyYAML —
  and merge into the tags column.
- **Where:** `markdown_chunks`, `index`, `chunk_metadata`.
- **Verify:** Selftest cases; forced reindex; eval holds. Needs P0-5.

### P2-4 · Wikilinks table + neighbor boost (L)

- **Problem:** `[[wikilinks]]` — the most Obsidian-native retrieval signal —
  are ignored entirely.
- **Fix:** At index time, extract `[[Target]]` / `[[Target|alias]]` into a
  `links(src_path, target)` table. At query time, give a small score boost to
  (or include as candidates) chunks from notes linked by the top first-stage
  matches; tag their `source` as `link` in `query_matches`.
- **Verify:** Eval holds or improves; inspect `source` in logs.

### P2-5 · Smarter chat follow-up retrieval (S/M)

- **Problem:** `conversation_query` (`rag.py:765-767`) concatenates the last
  3 questions verbatim, so a topic switch drags stale terms into retrieval
  until `/reset`.
- **Fix (per D3):** Recommended first step: keep prior-question terms only
  when they overlap the current question (or use only the last question).
  Optional later: one cheap LLM rewrite call.
- **Verify:** Selftest for the heuristic; manual chat topic-switch check.

### P2-6 · Use `modified_at` (S)

- **Problem:** Stored on every chunk, used by nothing — not filters, not
  ranking.
- **Fix:** Add `--since` (e.g., `30d` or a date) to the filter set, and a tiny
  recency tiebreak in the reranker (small enough not to fight relevance).
- **Verify:** Selftest for the filter; eval holds.

---

## P3 — optional / bigger

### P3-1 · Content-hash chunk ids (M)

Stable ids (`sha256(path + heading + text)[:16]`) survive edits, keep
`query_matches` and `expected_chunk_ids` meaningful over time, and let a
forced reindex preserve embeddings for unchanged text — making P0-5 nearly
free. Accept that pre-migration log rows keep old ids.

### P3-2 · Streaming answers (M)

`stream: true` SSE from the relay, printed incrementally in `ask` and `chat`.
Biggest felt improvement in chat mode; touches `post_json`'s single-shot
design.

### P3-3 · MCP server exposing vault search (M/L)

A small stdio MCP server (`rag.py mcp` or a separate file) exposing `search`
as a tool, so Claude Code and other agents can query the vault directly —
retrieval only, no relay chat model needed. Depends on D4.

---

## Suggested sequence

1. **Phase 1 (P0):** P0-5 → P0-1 → P0-2, then one forced reindex
   (one-time full re-embed, see D5) → run `eval` as a smoke check.
   P0-3 and P0-4 are independent and can land any time.
2. **Phase 2 (P1):** All six items are small and independent.
3. **Phase 3 (P2):** P2-1 first to establish the baseline; then P2-2, P2-3,
   P2-5, P2-6 individually — eval after each; P2-4 last (largest).
4. **Phase 4 (P3):** On demand.

## Verification baseline (before any change)

```bash
python rag.py selftest
python rag.py eval --limit 6        # record the current pass rate
# plus the fresh end-to-end check from README §Verification
```

Re-run after each phase; P2 changes additionally compare hit-rate/MRR against
the P2-1 baseline.
