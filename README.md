# Obsidian-vault-rag

**Local, cited, retrieval-augmented search over your Markdown notes.** Point it
at an Obsidian vault — or any folder of `.md` files — and ask questions in plain
language. It finds the most relevant passages, answers from *only* those
passages, and shows you exactly which notes and line ranges it used. Everything
runs locally against a single SQLite file; the only thing that leaves your
machine is the text you choose to embed and ask about, sent to an
OpenAI-compatible endpoint you configure.

```text
Markdown notes  →  SQLite chunks + embeddings  →  hybrid retrieval  →  cited answer
```

## Table Of Contents

- [Features](#features)
- [Quickstart](#quickstart)
- [Commands](#commands)
- [How It Works](#how-it-works)
- [Retrieval Quality](#retrieval-quality)
- [System Design](#system-design)
- [Data Model](#data-model)
- [Indexing And Chunking](#indexing)
- [Retrieval And Reranking](#retrieval)
- [Generation And Chat](#generation)
- [Query Logs And Evals](#query-logging)
- [MCP Server](#mcp-server)
- [Configuration, OCR, And PDFs](#config-and-secrets)
- [Scheduling](#scheduled-indexing)
- [Verification](#verification)
- [Audit Findings And Fix Plan](#audit-findings-and-fix-plan)
- [Limitations And Debugging](#limitations)
- [License](#license)

## Features

- **Hybrid retrieval** — semantic (vector) *and* keyword (BM25) search, merged
  and reranked, so both "what I meant" and "the exact command I typed" are
  findable.
- **Cited answers** — every `[1]`, `[2]` in an answer resolves to a real
  `path:line-range` source, so nothing dangles.
- **Obsidian-aware** — fence-aware headings, inline `#tags`, YAML frontmatter
  `tags:`, and `[[wikilinks]]` (with a neighbor boost at query time).
- **Streaming chat** — an interactive, history-aware REPL that streams tokens as
  they arrive and only pulls prior turns into retrieval when they're relevant.
- **Metadata filters** — narrow by path, folder, tag, or recency (`--since 30d`).
- **Local & inspectable** — one SQLite database holds the chunks, embeddings,
  keyword index, link graph, and a query-trace log you can debug against.
- **MCP server** — expose retrieval as tools so agents (Claude Code and others)
  can search your vault directly.
- **Provider-agnostic** — any OpenAI-compatible embeddings/chat endpoint; point
  embeddings and chat at different providers if you want.
- **Scheduled indexing** — one command installs a daily job to keep it fresh.

## Quickstart

```bash
uv sync                        # create .venv and install deps from uv.lock
cp .env.example .env           # then edit — see the minimum config below
uv run python rag.py index     # chunk + embed the vault
uv run python rag.py ask "what are my notes about binary search?"
```

The minimum `.env` is three variables — one OpenAI-compatible endpoint that
serves both embeddings and chat, its key, and the vault to index:

```bash
RAG_BASE_URL="https://your-openai-compatible-endpoint/v1"
RAG_API_KEY="YOUR_API_KEY_HERE"
RAG_VAULT="/path/to/your/obsidian/vault"
```

That's enough to run `index` and `ask`. Everything else in `.env.example` —
split embedding/chat providers, model names, chunking and retrieval knobs — is
optional and has sensible defaults; see [Config And Secrets](#config-and-secrets).

`sqlite-vec` is a loadable SQLite extension, so it needs a Python whose `sqlite3`
can load extensions; if `index` reports that it cannot, see
[Python And sqlite-vec](#python-and-sqlite-vec). `pip install -r requirements.txt`
works too.

## Commands

| Command | What it does | Example |
|---|---|---|
| `index` | Scan the vault, chunk, embed, build the indexes | `rag.py index` &nbsp;·&nbsp; `index --force` |
| `ask` | One-shot, cited answer to a question | `rag.py ask "how do I reload zsh?"` |
| `chat` | Interactive, history-aware REPL | `rag.py chat` |
| `search` | Show retrieved chunks only, no LLM call | `rag.py search "load_extension" --search keyword` |
| `logs` | Inspect recent query traces | `rag.py logs` &nbsp;·&nbsp; `logs --id 42` |
| `eval` | Score the retrieval regression set | `rag.py eval --compare` |
| `mcp` | Run the stdio MCP server | launched by an MCP client |
| `schedule` | Install a daily index job | `rag.py schedule --time 07:30` |
| `selftest` | Offline regression check | `rag.py selftest` |

The filters `--path`, `--folder`, `--tag`, and `--since` apply to `ask`, `chat`,
and `search` — see [Metadata Filters](#metadata-filters).

## How It Works

This is intentionally small and inspectable: one Python package (`vault_rag/`),
one SQLite database, no framework, and no separate vector service.

The two commands that carry the pipeline are `index` and `ask` (the full set is
in [Commands](#commands) above).

`index` scans the vault for `*.md` files, splits them into chunks, and writes
those chunks into `vault-rag.sqlite3`. It also calls the embeddings endpoint and
stores each chunk vector in the same database.

`ask` embeds the user question, retrieves the nearest stored chunk vectors from
SQLite, sends only those chunks plus the question to the chat endpoint, and
prints the model answer followed by a `## Sources` footer that resolves each
`[n]` citation to its `path:start-end` (and heading).

The model is instructed to answer only from the provided context and cite chunks
like `[1]`, `[2]`, etc. Printing the sources under the answer means those
citations resolve to real notes instead of dangling — the same footer `chat`
prints.

## Retrieval Quality

Retrieval quality is measured on a **self-contained synthetic corpus** committed
under `evals/fixtures/` — 19 generic technical notes (algorithms, databases, infra,
languages, distributed-systems patterns) and 25 natural-language questions. The
corpus ships with the repo so anyone can reproduce the numbers; it contains no
personal notes.

What the benchmark does, end to end:

1. Index the fixture vault into a throwaway SQLite database (never your real index).
2. For each question, run the **same retrieval path as `ask`** — embed the query,
   retrieve, rerank — but stop before the chat model. The eval measures whether the
   evidence was surfaced, since generation can't recover from a bad retrieval.
3. Record the rank of the first chunk whose note matches the expected answer, and
   report hit-rate@k and MRR across all three retrieval modes.

The question set is deliberately adversarial in two ways. It **pairs semantically
adjacent notes** (merge sort vs. quicksort, Postgres vs. MySQL/InnoDB indexing,
Python asyncio vs. Go goroutines) so a hit requires discriminating between
neighbors. And it includes **pure paraphrases** — questions worded with almost no
literal token overlap with their target note (e.g. "if a purchase message arrives
more than once, why is the shopper charged only once?" → `idempotency.md`) — which
lexical search cannot match by keyword.

Measured on the fixture corpus (chat model unused here;
`text-multilingual-embedding-002` embeddings, `candidates=30`):

| Mode | hit-rate@1 | MRR@1 | hit-rate@3 | MRR@3 |
|---|---|---|---|---|
| vector | 100% | 1.000 | 100% | 1.000 |
| hybrid | 96% | 0.960 | 100% | 0.973 |
| keyword | 92% | 0.920 | 96% | 0.933 |

- **hit-rate@k** — fraction of questions whose correct note appears in the top *k*.
- **MRR@k** — mean of `1/rank` of the first correct note (1.000 = always ranked first).

What the numbers show, honestly:

- **Keyword-only is brittle.** It misses the paraphrase questions outright — with no
  shared tokens, BM25 never retrieves the target and lands on an unrelated note
  (the "purchase message" question resolves to `kubernetes-pods.md`). This is the
  classic lexical gap, and it's exactly what the semantic arm exists to close.
- **Vector is strong on a corpus this clean.** The embedding model separates every
  adjacent pair and handles the paraphrases, so it tops the table here.
- **Hybrid is the robust choice, not the top-scorer.** It recovers keyword's
  paraphrase misses (reaching 100% hit-rate@3) without depending on either signal
  alone. It trails vector's MRR by a hair because keyword votes occasionally
  reshuffle the rank-1 slot — visible as the one hybrid miss at k=1 that becomes a
  hit at k=3. On a larger, noisier, or more jargon-heavy vault, where exact-token
  matches matter more, that keyword arm is what keeps hybrid ahead of pure vector.

So the benchmark's value is a **regression floor**: run it before and after a
chunking, embedding, or reranker change and these numbers must hold. It proves the
pipeline discriminates and closes the lexical gap — not that retrieval is infallible
at scale.

Reproduce it with the committed harness (uses only `RAG_BASE_URL` / `RAG_API_KEY`):

```bash
./evals/run_fixture_eval.sh        # top-k=3 by default, all three modes
K=1 ./evals/run_fixture_eval.sh    # strict: correct note must rank first
```

To benchmark against your **own** vault instead, point `rag.py eval` at a question
set you write in the same JSONL format — see [Retrieval Evals](#retrieval-evals).

## System Design

This is a small retrieval-augmented generation pipeline with three
responsibilities:

1. Ingestion: turn files into durable, addressable chunks.
2. Retrieval: choose the chunks that look relevant to the question.
3. Generation: ask an LLM to synthesize an answer from those chunks.

The runtime boundary is deliberately narrow: files and search indexes stay
local; only embedding inputs and the final grounded prompt go to the configured
OpenAI-compatible endpoints.

```mermaid
flowchart LR
    subgraph sources["Vault sources"]
        MD["Markdown notes"]
        MEDIA["Referenced images and PDFs"]
    end

    subgraph ingestion["Ingestion: rag.py index"]
        SCAN["Scan, hash, and invalidate"]
        PARSE["Parse metadata and split chunks"]
        OCR["Local OCR / PDF extraction"]
        EMBED["Batch missing embeddings"]
    end

    subgraph storage["SQLite: state and query indexes"]
        CHUNKS["chunks + JSON embeddings"]
        FTS["FTS5 chunk_fts"]
        VEC["sqlite-vec vec_chunks"]
        META["files, links, images, pdfs"]
        TRACE["queries + query_matches"]
    end

    subgraph query["Query: ask, chat, search, or MCP"]
        Q["Question"]
        QE["Query embedding"]
        FUSION["Reciprocal-rank merge"]
        RERANK["Deterministic reranker"]
        CONTEXT["Top cited chunks"]
        ANSWER["Grounded answer + sources"]
    end

    subgraph remote["Configured OpenAI-compatible endpoints"]
        EMBED_API["Embeddings API"]
        CHAT_API["Chat completions API"]
    end

    MD --> SCAN --> PARSE --> CHUNKS
    MEDIA --> OCR --> PARSE
    PARSE --> META
    CHUNKS --> EMBED --> EMBED_API --> CHUNKS
    CHUNKS --> FTS
    CHUNKS --> VEC
    Q --> QE --> EMBED_API --> VEC
    Q --> FTS
    VEC --> FUSION
    FTS --> FUSION --> RERANK --> CONTEXT
    META --> RERANK
    CONTEXT --> CHAT_API --> ANSWER --> TRACE
```

The two main execution paths are:

```text
rag.py index
  -> read Markdown files
  -> hash each file
  -> skip unchanged files
  -> split changed files by Markdown headings
  -> split oversized sections into smaller overlapping chunks
  -> embed missing or stale chunks with the configured embedding model
  -> store chunk text, metadata, and JSON vectors in chunks
  -> rebuild vec_chunks, a sqlite-vec virtual table
  -> rebuild chunk_fts, a SQLite FTS5 keyword index

rag.py ask "question"
  -> embed the question
  -> retrieve semantic candidates from vec_chunks
  -> retrieve keyword candidates from chunk_fts
  -> merge both result sets by reciprocal-rank score
  -> rerank the candidate pool
  -> format them as cited context
  -> POST to /chat/completions on the relay
  -> print the answer
```

The useful boundary is that retrieval and generation are separate. Retrieval is
deterministic local code: it decides what evidence the model is allowed to see.
Generation is the remote model call: it turns that evidence into prose. When an
answer is bad, debug retrieval first. If the right chunk was not selected, prompt
changes are the wrong fix.

The interview-level design decisions are:

| Decision | Why | Cost / failure mode |
|---|---|---|
| SQLite is the system of record | One inspectable, transactional artifact replaces a database plus vector service | Rebuilding FTS and vector projections is simple but not meant for millions of chunks |
| File and attachment hashes drive invalidation | Clean runs avoid re-chunking and re-embedding unchanged content | Every derived-input toggle must participate in invalidation; see the audit plan below |
| JSON embeddings are durable; `vec_chunks` is a projection | Stored vectors can rebuild sqlite-vec without paying the provider again | Configured dimensions must continue to match the virtual table |
| Vector and BM25 candidates merge by reciprocal rank | Scores from unrelated retrieval systems never need direct calibration | Candidate-pool size bounds recall |
| Reranking is deterministic and local | No second model call, latency, or nondeterministic ranking | Hand-tuned weights need eval coverage |
| Generation sees only numbered chunks | Citations connect claims to evidence and make grounding failures visible | A model can still misuse good context; logs separate retrieval from generation failures |
| Query traces and fixture evals are first-class | Bad answers can be reproduced and retrieval changes regression-tested | The synthetic fixture is a floor, not proof of quality on every vault |

## Data Model

SQLite has seven ordinary tables:

```sql
CREATE TABLE files (
  path TEXT PRIMARY KEY,
  hash TEXT NOT NULL
);

CREATE TABLE chunks (
  id TEXT PRIMARY KEY,
  path TEXT NOT NULL,
  heading TEXT,
  start_line INTEGER NOT NULL,
  end_line INTEGER NOT NULL,
  text TEXT NOT NULL,
  folder TEXT,
  filename TEXT,
  tags TEXT,
  modified_at INTEGER,
  embedding TEXT,
  embedding_model TEXT,
  image_path TEXT
);

CREATE TABLE queries (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  question TEXT NOT NULL,
  retrieval_question TEXT,
  limit_n INTEGER NOT NULL,
  candidate_n INTEGER,
  search_mode TEXT,
  chat_model TEXT NOT NULL,
  embed_model TEXT NOT NULL,
  answer TEXT NOT NULL,
  latency_ms INTEGER NOT NULL
);

CREATE TABLE query_matches (
  query_id INTEGER NOT NULL,
  rank INTEGER NOT NULL,
  chunk_id TEXT NOT NULL,
  path TEXT NOT NULL,
  heading TEXT,
  start_line INTEGER NOT NULL,
  end_line INTEGER NOT NULL,
  distance REAL,
  score REAL,
  source TEXT,
  image_path TEXT,
  PRIMARY KEY (query_id, rank)
);

CREATE TABLE links (
  src_path TEXT NOT NULL,   -- note that contains the [[wikilink]]
  target TEXT NOT NULL      -- raw link target (a note name, alias/heading stripped)
);

CREATE TABLE images (
  note_path TEXT NOT NULL,
  path TEXT NOT NULL,
  hash TEXT NOT NULL,
  ocr_text TEXT,
  PRIMARY KEY (note_path, path)
);

CREATE TABLE pdfs (
  note_path TEXT NOT NULL,
  path TEXT NOT NULL,
  hash TEXT NOT NULL,
  pages TEXT,
  PRIMARY KEY (note_path, path)
);
```

It also has two virtual tables:

```sql
CREATE VIRTUAL TABLE vec_chunks USING vec0(
  embedding float[768]
);

CREATE VIRTUAL TABLE chunk_fts USING fts5(
  id UNINDEXED,
  path,
  heading,
  text
);
```

`files` is for incremental indexing. The hash is `sha256(file_text)`. If the
hash did not change, the file is skipped.

`chunks` is the retrieval corpus. Each row is one piece of Markdown plus enough
metadata to cite where it came from:

```text
path:       coding-problems.md
heading:    Binary Search
start_line: 42
end_line:   96
text:       ...
folder:     
filename:   coding-problems.md
tags:       ["algorithm", "binary-search"]
modified_at: 1770000000
embedding:  [0.0123, -0.0456, ...]
```

The chunk id is a content hash:

```text
sha256(path + heading + text)[:16]
```

Because the id depends only on the path, heading, and text, a chunk keeps its id
when unrelated parts of the note change. Two consequences: `query_matches` and
eval `expected_chunk_ids` stay meaningful across edits, and a re-chunk (including
`index --force`) can reuse the stored embedding for every chunk whose text did
not change, so a forced reindex only re-embeds genuinely changed chunks. Two
byte-identical sections under the same heading hash to one id; the duplicate is
dropped, which also deduplicates repeated boilerplate.

`embedding` is stored as JSON text. That is not the most compact format, but it
keeps the first version inspectable with plain SQLite and Python. The current
model returns 768-dimensional vectors.

`vec_chunks` is rebuilt from `chunks.embedding`. It stores the same vectors in
the format sqlite-vec needs for nearest-neighbor search. The rowid of each
`vec_chunks` row matches the rowid of the corresponding `chunks` row:

```text
vec_chunks.rowid -> chunks.rowid
```

That makes retrieval a two-step operation:

1. Use sqlite-vec to find the nearest vector rowids.
2. Join those rowids back to `chunks` for text and citation metadata.

Keeping JSON vectors in `chunks` looks redundant, but it is deliberate. The JSON
column is the durable, easy-to-inspect source; `vec_chunks` is the query index.
If the sqlite-vec table is missing or stale, `python rag.py index` can rebuild
it without calling the embedding API again.

`chunk_fts` is the keyword index. It exists because embeddings are not good at
every retrieval problem. Exact error strings, command names, function names,
URLs, acronyms, and rare note titles often need lexical matching.

`queries` and `query_matches` are the debugging trail. Each answered question
records the user question, models, limit, latency, final answer, and the ranked
chunks that were sent as context. This is intentionally stored in the same
SQLite file as the index: one artifact is easier to inspect than a database plus
loose log files.

`folder`, `filename`, `tags`, and `modified_at` are structured metadata. They
support exact narrowing before the answer is generated. The vector embedding can
decide that two chunks have similar meaning; metadata decides whether a chunk is
from the requested folder, path pattern, or tag.

`links` is the `[[wikilink]]` graph. At index time each note's outbound links are
extracted (code fences stripped, array-literal false positives like `[[1,3]]`
dropped) and stored as `(src_path, target)`. It is refreshed on every `index`
run — the file text is already read for hashing, so this is free and a new
`links` table backfills without re-embedding. It drives the neighbor boost in
retrieval (see Reranking).

`images` and `pdfs` are incremental extraction caches keyed by both referencing
note and attachment path. Their byte hashes catch attachment changes even when
the Markdown note itself is unchanged. OCR text and per-page PDF text are cached
so a forced re-chunk does not rerun local extraction.

## Indexing

Indexing starts at the default vault:

```text
~/Library/Mobile Documents/iCloud~md~obsidian/Documents/iCloud Vault
```

You can override it:

```bash
python rag.py --vault "/path/to/vault" index
```

The indexer only reads Markdown:

```python
for path in sorted(vault.rglob("*.md")):
```

`rglob` descends into dot-directories, so the scan skips any path with a
component starting with `.` — `.obsidian`, `.git`, and Obsidian's `.trash`
(where "move deleted files to vault trash" sends deleted notes). Without this a
deleted note in `.trash/` would silently keep answering questions. Extra folders
can be excluded by name with `RAG_EXCLUDE` (comma-separated):

```bash
RAG_EXCLUDE=Template,Archive python rag.py index
```

For each file:

1. Compute `sha256(text)`.
2. Compare it with the previous hash in `files`.
3. If unchanged, skip the file.
4. If changed, delete that file's old chunks (after snapshotting their
   embeddings by content hash).
5. Re-split and insert fresh chunks, reusing the stored embedding for any chunk
   whose text is unchanged and leaving the rest empty.
6. Delete database rows for Markdown files that no longer exist.
7. Embed any chunk whose vector is still missing or whose `embedding_model` is
   stale.
8. Rebuild `vec_chunks` from the stored embeddings.

This gives cheap consistency without filesystem watchers. Re-running `index` is
the update mechanism.

The hash check skips a file when its text is unchanged. That is wrong after a
chunking-logic change (for example fence-aware headings): the file text is the
same, so the stale chunks would survive. Force a full re-chunk and re-embed with:

```bash
python rag.py index --force
```

`--force` ignores the stored hashes and re-chunks every note. Because chunk ids
are content hashes, it reuses the stored embedding for every chunk whose text is
unchanged and only re-embeds chunks that actually changed — so a forced reindex
after a chunking tweak is cheap, not a full re-embed. A plain `index` run
afterwards reports `0 changed files` again.

The main invariant is:

```text
files.path hash matches current note text
chunks rows for that path were produced from that exact text
chunks.embedding_model matches the configured embedding model
vec_chunks has one row per chunk row
```

The script preserves that by deleting and reinserting all chunks for a changed
file in one transaction. That is less clever than chunk-level diffing and much
harder to get wrong.

Embeddings are backfilled after chunk writes. This means a clean re-run can say
`0 changed files` but still embed chunks if a previous run stopped midway or the
embedding model changed.

Relay calls (embeddings and chat) retry transient failures — HTTP
`429/500/502/503/529` and timeouts — up to three attempts with exponential
backoff (1s, then 4s) before giving up, so a single blip no longer aborts a
long backfill. Each embedding batch is committed as it lands, so even a final
failure only means re-running `index` to resume.

A first (or `--force`) run embeds hundreds of chunks in batches over several
minutes. Each batch prints an `embedded {done}/{total} chunks` line to stderr so
the run does not look hung; stdout stays clean for the final summary line.

`vec_chunks` is rebuilt every index run. That is cheap for this vault and avoids
edge cases where a chunk row changes but the vector index is not updated.

## Chunking

The chunker is Markdown-aware in the minimal useful sense:

```text
# Heading starts a new chunk
## Heading also starts a new chunk
### Same
```

The current heading is stored with each chunk.

Heading detection is fence-aware. A heading is a line matching `^#{1,6}\s`
outside a fenced code block, so a shell comment or a `#include` / `#define` line
inside a ``` fence no longer splits a chunk or gets stored as a heading. The same
fence-stripping runs before Obsidian tag extraction, so `#include`, `#define`,
and CSS `#fff` inside code blocks are not harvested as tags.

A leading YAML frontmatter block (a `---` fence at the very top, closed by
another `---`) is stripped before chunking, so its keys do not pollute the first
chunk's text or its embedding. Line numbers are preserved, so citations still
point at real file lines. Frontmatter `tags:` are parsed with a small stdlib
reader — flow lists (`tags: [a, b]`), block lists (`tags:` then `- a` lines),
and bare scalars — and merged into every chunk's `tags`, so a note tagged only
in its header is still reachable with `--tag`.

Oversized sections are split around `RAG_CHUNK_CHARS`, default `3200`, with a
small overlap, default `300` characters:

```bash
RAG_CHUNK_CHARS=2400 RAG_CHUNK_OVERLAP=200 python rag.py index
```

The overlap is a cheap guard against cutting an explanation exactly where the
answer depends on the next paragraph.

Chunk size is a tradeoff:

1. Too small: retrieval may find fragments without enough surrounding context.
2. Too large: irrelevant text crowds out useful context in the model prompt.
3. Overlap helps boundary cases but duplicates some tokens.

## Retrieval

This repo uses hybrid retrieval by default.

At indexing time, each chunk is embedded from:

```text
path
heading
chunk text
```

At query time:

```text
question -> embedding vector
query vector -> sqlite_vec.serialize_float32(...)
vec_chunks.embedding MATCH ? AND k = limit
vec_chunks.rowid -> chunks.rowid
question terms -> FTS5 MATCH query
vector candidates + keyword candidates -> reciprocal-rank merge
merged candidates -> local reranker -> final --limit chunks
```

Filenames and headings are included in the document embedding input, so a
question like "shell recipes" can still find `Recipes/shell-recipes.md`.

The top chunks are passed to the model. Default limit:

```bash
python rag.py ask "question" --limit 6
```

`--candidates` controls how many first-stage results the reranker may inspect:

```bash
python rag.py ask "question" --limit 6 --candidates 30
```

The distinction matters. `--candidates` is retrieval recall; `--limit` is final
prompt budget. Raising candidates gives reranking more chances to find the right
evidence without necessarily sending more text to the LLM.

You can force one retrieval mode while debugging:

```bash
python rag.py ask "sqlite load_extension" --search vector
python rag.py ask "sqlite load_extension" --search keyword
python rag.py ask "sqlite load_extension" --search hybrid
```

The vector side runs through a `sqlite-vec` virtual table named `vec_chunks`,
then joins the matching rowids back to `chunks` for path, heading, line range,
and text.

The sqlite-vec query shape is:

```sql
SELECT c.path, c.heading, c.start_line, c.end_line, c.text, v.distance
FROM vec_chunks v
JOIN chunks c ON c.rowid = v.rowid
WHERE v.embedding MATCH ? AND k = ?
ORDER BY v.distance;
```

`distance` comes from sqlite-vec. Lower distance means closer vector match.

## Hybrid Search

Hybrid search solves the split between "meaning" and "literal text." Vector
search is good when the question uses different words than the note. Keyword
search is better when the question includes an exact command, symbol, error, or
proper noun.

The current flow is:

```text
question
  -> vector search top candidates from vec_chunks
  -> keyword search top candidates from chunk_fts
  -> merge by reciprocal-rank score
  -> tag candidates linked from the top matches (wikilink neighbor boost)
  -> rerank candidates using question-term evidence
  -> send final top --limit chunks to the LLM
```

The merge is intentionally plain. A chunk gets score from its vector rank, its
keyword rank, or both. Chunks found by both signals usually rise because two
different retrieval methods agree. The `source` field logged in `query_matches`
shows `vector`, `keyword`, or `vector+keyword`.

This avoids a common RAG failure: an embedding model understands the concept but
misses the one literal string the user typed. For example, `load_extension`, a
shell command, or a pasted error message should be retrievable even if the
embedding neighborhood is mediocre.

## Reranking

First-stage retrieval is optimized for recall: get plausible candidates from
vector and keyword search. Reranking is optimized for precision: decide which
few chunks should consume the final context window.

This project uses a deterministic local reranker instead of another model call.
For each candidate it computes:

```text
first-stage rank score  (min-max normalized to 0-1 across the candidate pool)
question-term overlap in path + heading + text  (whole-word, not substring)
extra title/path overlap
small boost when vector and keyword search both found the same chunk
neighbor boost for chunks linked from a top match (RAG_LINK_BOOST, default 0.15)
tiny recency tiebreak from modified_at (RAG_RERANK_RECENCY_WEIGHT, default 0.02)
```

The final score is `RAG_RERANK_FS_WEIGHT * first_stage + overlap + 0.25 *
title_overlap + source_agreement + RAG_RERANK_RECENCY_WEIGHT * recency`, where
`recency` is `modified_at` min-max normalized across the pool. The recency term
is deliberately tiny (default `0.02`) so a newer note only wins a near-tie; at
`0.03`+ it starts reshuffling relevant matches and the eval MRR drops. Two other
details matter:

- **Balanced blend.** The first-stage signal is min-max normalized to `0-1` and
  weighted (`RAG_RERANK_FS_WEIGHT`, default `1.5`) so it is comparable to lexical
  overlap. The earlier version added a raw `1/(60+rank)` term (~`0.016` at most)
  next to an overlap that ran `0-1`, a ~60× imbalance that made reranking a pure
  lexical-overlap sort and buried semantic-only matches. Overlap still rescues a
  strong exact match from a middling first-stage rank; it just no longer
  overrides the first stage wholesale.
- **Whole-word matching.** Overlap counts query *tokens* present in the
  candidate, not substrings, so "search" no longer matches "research".
- **Neighbor boost.** The top few first-stage matches (`RAG_LINK_SEED`, default
  5) seed a `[[wikilink]]` expansion: any pool chunk from a note those seeds link
  to gets a small bump (`RAG_LINK_BOOST`, default `0.15`) and its retrieval
  `source` is tagged `link` (so `query_matches` shows `vector+keyword+link`). A
  note linking to itself is skipped. This surfaces a note that a strong match
  explicitly points at even when its own first-stage score was middling.

That score replaces the raw first-stage score before logging and context
packing. The original merge score is kept as `first_stage_score` in memory while
the final `score` in `query_matches` is the rerank score. The weight was tuned
against the `eval` set (P2-1): hit-rate holds and MRR improves across hybrid,
vector, and keyword modes.

This solves a common large-scale RAG problem: the first 30 retrieved chunks may
contain the right evidence, but the top 6 by vector distance or keyword rank are
not always the best 6 for the actual question. A production system might replace
this with a cross-encoder reranker. The local version keeps the same interface:
retrieve more candidates than you send, rerank, then pack only the best context.

## Structured Lookup vs Semantic Search

For this repo, structured lookup means fields with exact meaning:

```text
path
heading
start_line
end_line
hash
```

Examples of structured operations:

```sql
SELECT * FROM chunks WHERE path = 'Recipes/shell-recipes.md';
SELECT * FROM chunks WHERE heading LIKE '%Binary Search%';
SELECT hash FROM files WHERE path = 'coding-problems.md';
```

The code uses structured lookup for:

1. Skipping unchanged files by hash.
2. Replacing chunks for one changed file.
3. Removing deleted files from the index.
4. Producing citations with path and line range.
5. Filtering retrieval by path, folder, and Obsidian-style tags.

Semantic search here means:

```text
chunk text -> embedding vector
question -> embedding vector
nearest vectors -> retrieved chunks
```

That is implemented by calling the configured embeddings endpoint (`RAG_EMBED_MODEL`,
default `text-multilingual-embedding-002`).

## Metadata Filters

Use filters when you know the scope:

```bash
python rag.py ask "how do I reload zsh config?" --folder "Tricks"
python rag.py ask "binary search details" --path "algorithm%"
python rag.py ask "project ideas" --tag project
python rag.py ask "what did I change recently?" --since 30d
```

`--path` uses SQL `LIKE`-style wildcards: `%` means any characters and `_` means
one character. Matching is case-insensitive, like SQL `LIKE`, so `--path
"algorithm%"` still matches `Algorithms.md`. `--folder` is an exact
relative folder match, such as `Recipes`. `--tag` can be repeated and may be
written with or without `#`; a chunk matches if it carries **any** of the
requested tags (OR). `--since` keeps only chunks whose note was modified on or
after a cutoff, written as a relative age (`30d`, `2w`, `12h`) or an ISO date
(`2026-01-31`); it reads the `modified_at` column. All filters compose, and each
applies to `ask`, `chat`, and `search`.

The implementation is deliberately simple. For filtered searches, sqlite-vec
returns the full local corpus ranked by vector distance, then Python applies the
metadata filters and keeps the requested `--limit`. This avoids a subtle recall
bug where a filtered result could be outside an arbitrary overfetch window. The
tradeoff is that filtered searches rank the whole vector table first. With about
two thousand chunks, that is the correct tradeoff; if the corpus grows by orders
of magnitude, the next step would be a vector store or sqlite-vec pattern that
supports efficient prefiltered search.

## Generation

After retrieval, the script formats context like this:

```text
[1] Recipes/shell-recipes.md:1-20
...

[2] coding-problems.md:42-96
...
```

Then it sends an OpenAI-compatible request to the relay:

```text
POST {base_url}/chat/completions
Authorization: Bearer {api_key}
model: gemini-flash-3.5-high
temperature: 0.1
```

The system message says:

```text
Answer using only the provided vault context.
If the context is not enough, say so.
Cite sources like [1].
```

That instruction does not make hallucination impossible. It just makes the
failure mode visible: if retrieval picked bad chunks, the answer should either
cite irrelevant context or say there is not enough context.

By default the request is sent with `stream: true` and the answer is printed
token by token as it arrives (the felt latency in `chat` is much lower this way).
The `## Sources` footer prints once the stream finishes. Set `RAG_STREAM=0` to
disable streaming and buffer the whole answer instead — that path also renders
the answer through `glow` on a terminal, which streaming cannot. On the rare
local-CA `curl` fallback the answer is fetched in one buffered request and
emitted at once. The full answer is stored in `queries.answer` either way.

## Chat Mode

`ask` is one-shot. `chat` is an interactive REPL for follow-up questions:

```bash
python rag.py chat
rag> what are my notes on binary search?
rag> what is its complexity?
rag> /reset
rag> /exit
```

Each turn runs the same retrieval and generation path as `ask` and prints the
answer with the same `## Sources` footer. Two things differ:

- **History-aware retrieval.** For a follow-up, the retrieval query prepends the
  recent questions, so "what is *its* complexity?" still retrieves binary-search
  chunks. A turn counts as a follow-up when it uses a referential pronoun
  (it/its/that/…) or reuses a content term from the recent thread. A fresh,
  self-contained question — no pronoun, no shared terms — retrieves on its own,
  so a topic switch does not drag stale terms into retrieval before you
  `/reset`. The conversation is also passed to the model, but only to resolve
  follow-up wording — answers still come only from the freshly retrieved vault
  context.
- **Errors do not end the session.** A transient relay error (a 429, a 5xx, a
  timeout) or a filter that matches nothing prints an `Error:` line and returns
  you to the prompt with your history intact, instead of exiting.

Quit with `/exit`, `/quit`, `:q`, `exit`, `quit`, or Ctrl-D. The same
`--limit`, `--candidates`, `--search`, `--path`, `--folder`, and `--tag` flags
as `ask` apply to the whole session.

## Query Logging

Every successful `ask` call writes a trace into SQLite:

```bash
python rag.py ask "what did I write about sqlite load_extension?"
python rag.py logs --limit 5
```

`queries` stores the question, the `retrieval_question` actually sent to search
(they differ in `chat`, where prior turns are folded in), answer, model names,
selected `--limit`, `--candidates`, search mode, and latency. `query_matches`
stores one row per retrieved chunk with its rank, source path, line range,
sqlite-vec distance, final rerank score, and retrieval source.

This solves the most common RAG debugging problem: a bad answer can come from
retrieval, prompting, or model behavior. The log lets you check the first
failure point. If the right chunk was absent from `query_matches`, the retrieval
strategy needs work. If the right chunk was present but the answer ignored it,
the prompt or model choice is the next suspect.

`logs --limit N` lists the most recent queries; `logs --id N` dumps one query in
full — the question, the actual retrieval query (which differs in `chat`), every
retrieved chunk with its rank, source, distance, and score, and the stored
answer:

```bash
python rag.py logs --limit 5
python rag.py logs --id 42
```

## Retrieval Evals

The repo has a retrieval regression set in `evals/fixtures/questions.jsonl` — about two
dozen questions spanning representative notes in the vault:

```json
{"question":"how do I locate an element in a sorted list in logarithmic time?","expected_paths":["binary-search.md"]}
```

Run it with:

```bash
python rag.py eval --limit 6
python rag.py eval --limit 6 --compare   # hybrid vs vector vs keyword
```

Each eval embeds the question, runs the same retrieval path as `ask`, and records
the rank of the first match whose path or chunk id is expected. It does not call
the chat model. That is deliberate: this eval answers the first system-design
question, "did retrieval surface the evidence?" If retrieval fails, answer
generation cannot recover reliably.

Two metrics are reported:

```text
hit-rate@k   fraction of questions whose expected note appears in the top k
MRR          mean of 1/rank of the first expected hit (0 when it is missed)
```

`hit-rate@k` answers "was the evidence retrieved at all?"; MRR answers "was it
ranked near the top?" A change that only reshuffles winners moves MRR without
moving hit-rate, so the two together tell whether a chunking or reranker change
actually helped. `--compare` scores all three retrieval modes in one pass so the
numbers sit side by side. `eval` reports metrics and exits 0; compare the numbers
across a change rather than relying on an all-or-nothing pass.

The JSONL format is intentionally small:

```text
question              natural-language user question
expected_paths        acceptable source note paths
expected_chunk_ids    optional exact chunk ids when path-level matching is weak
```

This gives a baseline before changing chunking, embeddings, hybrid search, or
reranking. Every retrieval-quality change should hold or improve these numbers.
The local version starts with the part that catches the most expensive mistake:
changing retrieval and not noticing that known questions no longer find known
notes.

## MCP Server

An agent such as Claude Code can already run `python rag.py search`, but only by
spawning a subprocess and scraping its stdout. That is brittle and keeps
retrieval outside the agent's own tool loop. The problem the MCP server solves is
making vault retrieval a *native* capability: the agent calls a tool, gets
structured evidence back, and decides what to read next — no subprocess, no
text-scraping.

It is a **stdio** server, not a long-running daemon. You do not start it by hand:
the MCP client (Claude Code, etc.) launches `rag.py mcp` as a child process on
demand, exchanges newline-delimited JSON-RPC 2.0 messages over stdin/stdout
(`initialize`, `tools/list`, `tools/call`), and stops it when the session ends.
Registering it is all that is needed. Running the command directly just blocks
waiting for JSON-RPC on stdin, which is only useful for manual testing:

```bash
python rag.py mcp
```

Register it with Claude Code by pointing at the repo's venv Python and
`rag.py mcp`:

```bash
claude mcp add vault-rag -- /ABS/PATH/.venv/bin/python /ABS/PATH/rag.py mcp
```

The absolute venv path matters: `sqlite-vec` needs a Python build that can load
SQLite extensions (some system Python builds cannot — see
[Python And sqlite-vec](#python-and-sqlite-vec)). Credentials and the index are
read from the repo-local `.env` and `vault-rag.sqlite3`, both resolved next to
`rag.py`, so the absolute path is all the client needs — the working directory it
is launched from does not matter.

### Setup steps

```bash
# 1. Make sure the index is built and current (the server reads it, never writes).
python rag.py index

# 2. Make sure .env has the embedding relay config (search embeds the query).
#    See "Config And Secrets" for the variables.

# 3. Register the server with Claude Code, using absolute paths to the venv
#    Python and rag.py (choose a scope: --scope local | user | project).
claude mcp add vault-rag -- /ABS/PATH/.venv/bin/python /ABS/PATH/rag.py mcp

# 4. Verify it connected and its tools are visible.
claude mcp list         # or run /mcp inside a Claude Code session
```

You do not launch the server yourself — Claude Code spawns `rag.py mcp` on demand
per session and stops it when the session ends. To share the server with anyone
who clones the repo, use `--scope project`, which writes a committed `.mcp.json`:

```json
{ "mcpServers": { "vault-rag": {
    "command": "/ABS/PATH/.venv/bin/python",
    "args": ["/ABS/PATH/rag.py", "mcp"] } } }
```

Once connected, the tools appear to the model as `mcp__vault-rag__search` and
`mcp__vault-rag__get_note`; the model calls them on its own when a request looks
like it needs the vault, or when you ask it to search explicitly. Other
MCP-capable clients (Claude Desktop, etc.) use the same command/args in their own
config format.

### Why hand-rolled, not the SDK

The official `mcp` SDK would pull pydantic, anyio, and their transitive
dependencies into a project with a deliberately small dependency set (`sqlite-vec`,
`certifi` for TLS, and a local OCR engine). The protocol surface actually
needed here — `initialize`, `tools/list`, `tools/call`, `ping` — is small and
has been stable across recent spec versions, so it is a few dozen lines of
stdlib JSON handling. Paying a dependency tree to avoid that code is the wrong
trade for this repo.

### The two tools

- **`search`** — the agent needs the *evidence*, not a subprocess. Returns the
  top chunks for a query, each with its citation (`path:start-end`), heading,
  retrieval source (`vector` / `keyword` / `vector+keyword+link`), rerank score,
  and the full chunk text. It takes the same knobs as the CLI (`limit`,
  `candidates`, `mode`, `path`, `folder`, `tag`, `since`).
- **`get_note`** — a chunk is a bounded slice (split around 3200 characters per
  heading section), so a hit near a boundary can cut off mid-explanation. This
  tool reads the full note, or a specific line range, so the agent can expand
  context around a citation `search` already returned.

### Why `get_note` only reads indexed notes

An exposed file-reading tool is a path-traversal and secret-exfiltration risk: an
agent (or a prompt-injected one) could ask for `../../.env` or `/etc/passwd`. The
tool's one access-control rule is that the requested path must already be a row
in the `files` index. That single check does two jobs: it blocks traversal (a
path outside the vault is simply "not an indexed note", with no filesystem probe
on attacker-controlled input) and guarantees the note exists. A note larger than
20k characters is truncated with a hint to pass a line range, so a single call to
a huge note cannot flood the agent's context.

### Why it still needs the relay

Retrieval is not purely local. Document embeddings are computed once at `index`
time and cached, but hybrid and vector search must embed the *query* — a new
string on every call — against the relay's `/embeddings` endpoint. So the server
depends on `.env` relay config exactly like the CLI. The architectural exception
is `mode: "keyword"`: pure local FTS should need no relay, at lower retrieval
quality. The current implementation still embeds before choosing that branch;
this verified defect is tracked in
[Audit Findings And Fix Plan](#audit-findings-and-fix-plan).

### Why status goes to stderr and tool errors do not crash the server

On stdio, stdout *is* the message channel — a single stray byte there corrupts
the JSON-RPC stream and breaks the client. So the server writes only protocol
messages to stdout and every status line to stderr. Separately, a tool that
raises — a failed embed call, a stale vector index, a rejected path — must not
take down a long-lived server. Those are returned as `isError` tool results the
agent can read and react to, while protocol-level mistakes (unknown method,
unknown tool) get JSON-RPC errors. The read loop keeps running until the client
closes stdin.

## Config And Secrets

Everything configurable is read from the environment, with a repo-local `.env`
as the fallback source. Copy the committed template and fill it in:

```bash
cp .env.example .env
```

`.env` is git-ignored; `.env.example` is the committed, secret-free template.
Lookup order is: **exported environment variables first, then `.env`** — an
exported value always wins. `.env` is loaded relative to `rag.py`, so it is found
regardless of the working directory (which is why scheduled jobs and MCP clients
work from any cwd).

### Endpoints

The tool talks to any OpenAI-compatible API. The simplest setup uses one endpoint
and key for both embeddings and chat:

```bash
RAG_BASE_URL="https://your-endpoint/v1"
RAG_API_KEY="..."
```

Embeddings and chat can also point at **different** providers — for example a
local embedding server plus a hosted chat model. A service-specific variable wins
over the shared `RAG_BASE_URL` / `RAG_API_KEY`:

```bash
RAG_EMBED_BASE_URL / RAG_EMBED_API_KEY   # embeddings only
RAG_CHAT_BASE_URL  / RAG_CHAT_API_KEY    # chat only
```

### Vault, database, and models

```bash
RAG_VAULT="/path/to/your/vault"      # folder of Markdown notes to index
RAG_DB="/path/to/vault-rag.sqlite3"  # defaults to next to rag.py
RAG_CHAT_MODEL="gemini-flash-3.5-high"
RAG_EMBED_MODEL="text-multilingual-embedding-002"
RAG_EMBED_DIMS="768"                 # must match the embedding model's output
RAG_EMBED_BATCH="16"
RAG_EXCLUDE="Template,Archive"       # extra folders to skip (dot-dirs always skipped)
```

### Retrieval and output tuning

All optional, with the defaults documented under [Reranking](#reranking):
`RAG_CHUNK_CHARS`, `RAG_CHUNK_OVERLAP`, `RAG_CANDIDATES`, `RAG_RERANK_FS_WEIGHT`,
`RAG_RERANK_RECENCY_WEIGHT`, `RAG_LINK_SEED`, `RAG_LINK_BOOST`. `RAG_STREAM=0`
turns off token streaming in `ask`/`chat` and buffers the answer (rendered with
`glow` when available).

### OCR (optional)

Off by default. When enabled, `index` extracts text from images embedded in notes
(`![alt](path)` and Obsidian `![[image]]`, formats `png/jpg/jpeg/webp`) and stores
it as ordinary searchable chunks attached to the note; a hit cites the image as
`note.md:120 (image: image-66.png)`. OCR runs locally, is incremental (an image is
re-OCR'd only when its bytes change, tracked in an `images` table), and a note is
re-chunked when one of its images changes even if the note text did not.

```bash
RAG_OCR=1                 # opt in (off unless truthy)
RAG_OCR_ENGINE=auto       # auto | apple | tesseract
RAG_OCR_LANG=eng          # tesseract language(s), e.g. eng+deu (Apple ignores it)
```

`auto` prefers **Apple Vision** and falls back to the **`tesseract`** binary. The
Apple Vision engine now ships by default (the `ocrmac` dependency, macOS only), so
`uv sync` / `pip install -r requirements.txt` installs it out of the box; the
tesseract fallback is a system binary (`brew install tesseract` / your package
manager) for non-macOS or non-Apple use. Both are local, so no image leaves the
machine — the runtime stays opt-in for manual runs (nothing is processed unless
you ask), while the [scheduled index](#scheduled-indexing) turns it on
automatically. The first run after enabling OCR is a one-time backfill that embeds
every image's text. Non-text images (diagrams/photos with no readable text) yield
nothing and are skipped; image description stays out of scope because it needs a
local vision model, substantially more dependencies, and accepts hallucinated
descriptions as searchable evidence.

### PDFs (optional, on top of OCR)

A second opt-in that extends OCR to PDFs referenced in notes — embedded
(`![[manual.pdf]]`) **or plainly linked** (`[[manual.pdf]]`,
`[manual](manual.pdf)`), since linking is the common Obsidian idiom for PDFs.
Loose PDFs nobody references are never indexed. Each PDF's embedded text is
extracted per page; a page with little or no text (a scanned page) is rendered
to an image and run through the OCR engine. Useful pages become ordinary chunks
attached to the referencing note, and a hit cites the exact page:
`note.md:42 (pdf: manual.pdf p.12)`.

```bash
RAG_OCR=1                  # required — PDF support rides on the OCR engine
RAG_OCR_PDF=1              # opt in (off unless truthy)
RAG_OCR_PDF_MAX_PAGES=100  # per-PDF page cap (skips the rest with a stderr note)
```

Requires poppler's `pdftotext`/`pdftoppm` binaries (`brew install poppler` / your
package manager) — a missing binary fails fast with that hint, so the
[scheduled index](#scheduled-indexing) installs poppler via Homebrew for you and
only turns PDF on once it is present. Everything is
local and incremental: a PDF is reprocessed only when its bytes change (tracked
in a `pdfs` table, per-page text cached), a note re-chunks when a PDF it
references changes, and a broken or encrypted PDF is warned about and skipped
rather than aborting the run.

## Python And sqlite-vec

`sqlite-vec` is a loadable SQLite extension, so the Python running this tool must
have a `sqlite3` module built with extension loading enabled. Some Python builds
ship with it disabled — if so you will see:

```text
This Python sqlite3 cannot load extensions
```

Dependencies (and the interpreter) are managed with [uv](https://docs.astral.sh/uv/):

```bash
uv sync                 # resolves and installs from uv.lock into .venv
uv run python rag.py index
```

`uv sync` creates `.venv` and installs `sqlite-vec`, `certifi`, and (on macOS)
the `ocrmac` OCR engine from the pinned `uv.lock`. uv's own managed CPython builds (python-build-standalone) **do** ship
with loadable SQLite extensions enabled — verified with `sqlite-vec` — so a plain
`uv sync` on a fresh machine works with no extra setup. Optionally pin the version
for reproducibility:

```bash
uv python pin 3.13      # writes .python-version
uv sync
```

The extension caveat only bites certain *system* Python builds. If you already
have a `.venv` from another interpreter and hit "cannot load extensions", either
re-create it from uv's Python (`rm -rf .venv && uv sync`) or point uv at a capable
one (`uv venv --python /path/to/extension-capable/python && uv sync`).

Prefer `pip`? `python -m venv .venv && pip install -r requirements.txt` works the
same way, as long as that Python can load extensions. `pyproject.toml` +
`uv.lock` are the source of truth for dependencies; `requirements.txt` mirrors
them for pip users.

## TLS Fallback

Some Python installations lack a usable CA bundle, so HTTPS verification fails
(this is common with certain macOS Python builds). The primary path avoids that:
`certifi` is a pinned dependency and the TLS context is built from
`certifi.where()`, which works across platforms. If verification still fails
specifically because of a CA-bundle issue, the code falls back to `curl`, which
uses the operating system's trust store.

The curl fallback passes the bearer token through a mode-600 temp file
(`-H @file`) rather than the command line, so the secret never appears in `ps`
output. It does not disable TLS verification.

## Update Flow

There is no file watcher.

Use:

```bash
python rag.py index
```

Run it after editing notes. Because indexing is hash-based, unchanged files are
skipped, so a clean re-run reports `0 changed files`, `0 embedded chunks`, and
rebuilds one `sqlite-vec` row per chunk.

After a change to the chunking logic itself, re-run with `--force` so unchanged
files are re-chunked instead of skipped:

```bash
python rag.py index --force
```

Add a watcher only if manually re-running this becomes annoying.

### Scheduled indexing

To keep the index fresh without remembering to run it, install a daily job:

```bash
python rag.py schedule                 # daily at 23:00
python rag.py schedule --time 07:30    # pick a time (24-hour HH:MM)
python rag.py schedule --dry-run       # print what it would create, change nothing
python rag.py schedule --uninstall     # remove the job
```

The command prints every file and command it creates. On macOS it installs a
launchd LaunchAgent and loads it:

```text
Scheduled the daily index at 23:00 (macOS launchd).

Created / added:
  plist:  ~/Library/LaunchAgents/com.vault-rag.daily-index.plist
  runs:   /bin/bash /ABS/PATH/scripts/daily-index.sh
  loaded: launchctl load -w ~/Library/LaunchAgents/com.vault-rag.daily-index.plist
```

On other platforms it prints a ready-to-install `cron` line instead of touching
your crontab. Either way the schedule points at the self-contained wrapper
[`scripts/daily-index.sh`](scripts/daily-index.sh), which handles concurrency
(an atomic `mkdir` lock so a slow run never overlaps the next) and writes a
timestamped log under `~/.local/state/vault-rag/logs` (override with
`RAG_LOG_DIR`). The wrapper derives the repo path from its own location, so it
runs correctly no matter where the scheduler invokes it from.

The scheduled run indexes with **OCR and PDF enabled** (`RAG_OCR=1` and, when
poppler is present, `RAG_OCR_PDF=1`) so images and referenced PDFs stay
searchable without anyone setting the flags. The Apple Vision OCR engine is
already in the venv; the wrapper additionally installs poppler (for PDF text) and
tesseract (the OCR fallback) via Homebrew if they are missing. This is
best-effort — a brew failure never blocks the index, and if poppler still is not
found the run proceeds with OCR only rather than aborting. The toggles honor
`.env` with the same precedence as every other setting (an exported value wins,
then `.env`, then the default), so setting `RAG_OCR=0` (or `RAG_OCR_PDF=0`) in
`.env` opts the scheduled run back out.

## Verification

Local self-check:

```bash
python rag.py selftest
```

Syntax and shell checks:

```bash
python -m compileall -q rag.py vault_rag
bash -n scripts/daily-index.sh evals/run_fixture_eval.sh
```

Fresh end-to-end check:

```bash
DB=/tmp/obsidian-vault-rag-e2e.sqlite3
rm -f "$DB"
python rag.py --db "$DB" index
python rag.py --db "$DB" ask "what are my notes about shell recipes?"
python rag.py --db "$DB" ask "what are my notes about binary search?"
rm -f "$DB"
```

That tests:

1. Markdown scan.
2. SQLite writes.
3. Embedding API calls.
4. Endpoint auth.
5. sqlite-vec index rebuild.
6. Vector retrieval.
7. Chat answer generation.

## Audit Findings And Fix Plan

The 2026-07-10 repository audit ran the offline selftest, Python compilation,
shell parsing, caller/dependency scans, and focused reproductions. The selftest
passed; Ruff was not installed in the locked environment, so lint is not part of
that result. Runtime fixes are deliberately separate from this documentation
consolidation.

| Priority | Verified defect | Root fix | Regression check |
|---|---|---|---|
| P0 | A missing or unavailable vault is interpreted as empty, so `index` deletes every stored note | Before opening or mutating the database, require `vault.is_dir()` and fail with the resolved path | Seed a temporary DB, index a nonexistent vault, assert the command fails and rows remain |
| P0 | Disabling OCR or PDF leaves old derived chunks searchable | Treat disabled ingestion as desired empty attachment state and invalidate its cache/chunks on transitions | Index a note with stub OCR/PDF, disable both, reindex unchanged Markdown, assert derived rows are gone |
| P1 | Keyword-only search calls the embeddings endpoint before selecting FTS | Move query embedding inside the vector/hybrid branches of `search_con` | Stub `embed_texts` to fail; keyword search must still return the FTS hit |
| P1 | `split_long` estimates overlap lines with `OVERLAP // 80`, producing incorrect citations | Track the exact character slice and count its newlines when advancing `start_line` | Split known numbered lines and assert every reported range matches its source lines |
| P1 | Invalid chunk config can stop `split_long` making progress and hang indexing | Validate `0 <= RAG_CHUNK_OVERLAP < RAG_CHUNK_CHARS` and positive batch, dimension, and candidate values at config load | Start a subprocess with equal overlap/size and assert a fast, actionable failure |
| P2 | Relative configured paths vary with cwd despite the repo-root stability claim | Resolve relative `RAG_VAULT`, `RAG_DB`, and `RAG_EVALS` against `REPO_ROOT` in one shared helper | Load config from two working directories and assert identical absolute paths |
| P2 | On non-macOS, `schedule --uninstall` prints installation instructions | Branch on `uninstall` before emitting manual cron guidance | Patch the platform in the offline selftest and assert removal guidance |

Fix in that order. Each runtime change should be one shared guard or branch plus
one regression check in `selftest`; run the fixture eval after retrieval or
chunking changes. Do not combine fixes with reranker tuning or unrelated
refactors, because that makes regressions harder to attribute.

The complexity-only follow-up is smaller: delete production-dead
`rank_by_embedding`/`cosine`, `eval_hit`, and `ocr_image`, plus the committed
machine-specific launchd plist that duplicates `schedule.py`. That is optional
cleanup, not a prerequisite for the correctness fixes.

## Limitations

Current deliberate limits:

1. OCR runs only when asked. The Apple Vision engine ships by default and the
   [scheduled index](#scheduled-indexing) enables OCR + PDF automatically, but a
   manual `index` leaves them off unless you set `RAG_OCR=1` (and `RAG_OCR_PDF=1`).
   Text inside embedded images (`png/jpg/jpeg/webp`) is made searchable with a
   local engine (Apple Vision, else the `tesseract` binary — see `RAG_OCR_ENGINE`)
   so no image leaves the machine, and only images embedded in notes are processed.
   PDFs ride on the OCR engine (`RAG_OCR_PDF=1`, poppler required) and cover
   referenced PDFs only; describing non-text images (diagrams/photos) is still out
   of scope.
2. Partial Obsidian parsing: inline `#tags` (fence-aware), YAML frontmatter
   `tags:`, outbound `[[wikilinks]]`, and image/PDF references (for OCR) are
   parsed; backlinks (the reverse direction) are not.
3. No watcher.
4. No approximate ANN tuning; sqlite-vec is enough for this local corpus.

These are not hard problems. They are deferred until the current version misses
real questions; correctness work in the audit plan comes first.

## Debugging Bad Answers

Bad answers usually come from one of three places:

1. The note was not indexed: run `python rag.py index`.
2. Retrieval picked the wrong chunks: inspect exactly what retrieval returns —
   with no LLM call — using `search`, then adjust `--limit`, `--candidates`, or
   `--search`:

   ```bash
   python rag.py search "sqlite load_extension" --search keyword
   python rag.py search "binary search" --candidates 50
   ```

   `search` prints, per match, its rank, rerank score, retrieval source
   (`vector` / `keyword` / `vector+keyword`), `path:start-end`, heading, and a
   snippet. To review a question you already asked, `logs --id N` shows the
   chunks that were actually sent to the model.
3. The right chunks were retrieved but the model ignored them: tighten the prompt
   or use a stronger chat model.

Do not start by changing the model. First prove the right evidence is being sent
to the model — `search` and `logs --id N` are how you prove it.

If retrieval fails with:

```text
sqlite-vec index is stale
```

run:

```bash
python rag.py index
```

That rebuilds `vec_chunks` from the stored embeddings. It should not call the
embedding API again unless chunks are missing vectors or the embedding model
changed.

## License

Copyright (C) 2026 wilmtang <wilm.tang@outlook.com>

This program is free software: you can redistribute it and/or modify it under the
terms of the GNU Affero General Public License as published by the Free Software
Foundation, either version 3 of the License, or (at your option) any later
version. It is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE. See the [LICENSE](LICENSE) file (GNU AGPL-3.0) for details.
