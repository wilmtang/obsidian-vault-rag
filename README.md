# Obsidian Vault RAG

Tiny local RAG for the iCloud Obsidian vault.

```bash
cd ~/Dev/obsidian-vault-rag
python3 rag.py index
python3 rag.py ask "what are my notes about binary search?"
```

The short version:

```text
Markdown notes -> SQLite chunks -> local retrieval -> Gemini Vertex Relay answer
```

This is intentionally boring. There is one Python file, one SQLite database, no
framework, no copied API key, and no vector database yet.

## What This Does

The script has two commands:

```bash
python3 rag.py index
python3 rag.py ask "question"
```

`index` scans the vault for `*.md` files, splits them into chunks, and writes
those chunks into `vault-rag.sqlite3`.

`ask` retrieves the most relevant chunks from SQLite, sends only those chunks
plus the user question to the Gemini Vertex Relay, and prints the model answer.

The model is instructed to answer only from the provided context and cite chunks
like `[1]`, `[2]`, etc.

## System Design

This is a small retrieval-augmented generation pipeline with three
responsibilities:

1. Ingestion: turn files into durable, addressable chunks.
2. Retrieval: choose the chunks that look relevant to the question.
3. Generation: ask an LLM to synthesize an answer from those chunks.

The code keeps those responsibilities simple:

```text
rag.py index
  -> read Markdown files
  -> hash each file
  -> skip unchanged files
  -> split changed files by Markdown headings
  -> split oversized sections into smaller overlapping chunks
  -> store chunk text and metadata in SQLite

rag.py ask "question"
  -> load chunks from SQLite
  -> score chunks against the question
  -> take top N chunks
  -> format them as cited context
  -> POST to /chat/completions on the relay
  -> print the answer
```

The useful boundary is that retrieval and generation are separate. Retrieval is
deterministic local code: it decides what evidence the model is allowed to see.
Generation is the remote model call: it turns that evidence into prose. When an
answer is bad, debug retrieval first. If the right chunk was not selected, prompt
changes are the wrong fix.

## Data Model

SQLite has two tables:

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
  text TEXT NOT NULL
);
```

`files` is for incremental indexing. The hash is `sha256(file_text)`. If the
hash did not change, the file is skipped.

`chunks` is the retrieval corpus. Each row is one piece of Markdown plus enough
metadata to cite where it came from:

```text
path:       coding-problems.md
heading:    1008. Construct Binary Search Tree from Preorder Traversal
start_line: 1234
end_line:   1288
text:       ...
```

The chunk id is currently:

```text
{relative_path}:{chunk_number}
```

That is enough for this vault. If the database needed stable chunk ids across
heading edits, the next step would be content-hash ids.

Why not store embeddings here yet? Because the current retrieval path does not
produce embeddings. Adding an `embedding` column before there is an embedding
model would make the schema look more serious without making answers better.

## Indexing

Indexing starts at the default vault:

```text
~/Library/Mobile Documents/iCloud~md~obsidian/Documents/iCloud Vault
```

You can override it:

```bash
python3 rag.py --vault "/path/to/vault" index
```

The indexer only reads Markdown:

```python
for path in sorted(vault.rglob("*.md")):
```

For each file:

1. Compute `sha256(text)`.
2. Compare it with the previous hash in `files`.
3. If unchanged, skip the file.
4. If changed, delete that file's old chunks.
5. Re-split and insert fresh chunks.
6. Delete database rows for Markdown files that no longer exist.

This gives cheap consistency without filesystem watchers. Re-running `index` is
the update mechanism.

The main invariant is:

```text
files.path hash matches current note text
chunks rows for that path were produced from that exact text
```

The script preserves that by deleting and reinserting all chunks for a changed
file in one transaction. That is less clever than chunk-level diffing and much
harder to get wrong.

## Chunking

The chunker is Markdown-aware in the minimal useful sense:

```text
# Heading starts a new chunk
## Heading also starts a new chunk
### Same
```

The current heading is stored with each chunk.

Oversized sections are split around `RAG_CHUNK_CHARS`, default `3200`, with a
small overlap, default `300` characters:

```bash
RAG_CHUNK_CHARS=2400 RAG_CHUNK_OVERLAP=200 python3 rag.py index
```

The overlap is a cheap guard against cutting an explanation exactly where the
answer depends on the next paragraph.

Chunk size is a tradeoff:

1. Too small: retrieval may find fragments without enough surrounding context.
2. Too large: irrelevant text crowds out useful context in the model prompt.
3. Overlap helps boundary cases but duplicates some tokens.

## Retrieval

This repo currently does lexical retrieval, not semantic vector search.

At query time, the script tokenizes:

```text
question
path + heading + chunk text
```

Then it scores each chunk with a small TF-IDF-like formula:

```text
score += (1 + log(term_frequency)) * query_term_frequency * inverse_document_frequency
```

Common English stop words like `the`, `what`, and `how` are ignored. Filenames
and headings are included in scoring, so a question like "shell-recipes" can find
`Recipes/shell-recipes.md` even if the exact words are sparse inside the chunk.

The top chunks are passed to the model. Default limit:

```bash
python3 rag.py ask "question" --limit 6
```

This is O(number of chunks) per question. For the current vault, that is fine.
If the vault grows to tens of thousands of chunks, this is the first part to
replace with SQLite FTS, sqlite-vec, or another vector index.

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

Semantic search would mean:

```text
chunk text -> embedding vector
question -> embedding vector
nearest vectors -> retrieved chunks
```

That is not implemented yet. The existing Gemini relay currently exposes chat
models, and `/v1/embeddings` rejected `text-embedding-004`, so adding embeddings
would first require exposing an embedding model through the relay or calling an
embedding provider directly.

## Generation

After retrieval, the script formats context like this:

```text
[1] Recipes/shell-recipes.md:1-20
...

[2] coding-problems.md:1234-1288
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

## Config And Secrets

No API key is copied into this repo.

Runtime lookup order:

1. `LITELLM_MASTER_KEY` / `RAG_BASE_URL`
2. `OPENAI_API_KEY` / `OPENAI_BASE_URL`
3. `PROXY_URL` and `API_KEY` in
   `~/Dev/gemini-vertex-relay/validate_billing_setup.sh`

Default model:

```bash
RAG_CHAT_MODEL=gemini-flash-3.5-high python3 rag.py ask "question"
```

The fallback to `validate_billing_setup.sh` exists because that project already
has the relay endpoint and bearer key. It is convenient, but it is also brittle:
renaming that file or moving the key breaks this script. The cleaner long-term
version is environment variables.

## TLS Fallback

Python HTTPS can fail on macOS when the selected Python installation does not
have a usable CA bundle. The script first tries `urllib` with `certifi` if
available. If certificate verification fails specifically because of that CA
bundle issue, it falls back to `curl`, which uses macOS trust.

It does not disable TLS verification.

## Update Flow

There is no file watcher.

Use:

```bash
python3 rag.py index
```

Run it after editing notes. Because indexing is hash-based, unchanged files are
skipped. In the current vault, a clean re-run reports `0 changed files`.

Add a watcher only if manually re-running this becomes annoying.

## Verification

Local self-check:

```bash
python3 rag.py selftest
```

Syntax check:

```bash
python3 -m py_compile rag.py
```

Fresh end-to-end check:

```bash
DB=/tmp/obsidian-vault-rag-e2e.sqlite3
rm -f "$DB"
python3 rag.py --db "$DB" index
python3 rag.py --db "$DB" ask "what are my notes about shell-recipes?"
python3 rag.py --db "$DB" ask "what are my notes about binary search?"
rm -f "$DB"
```

That tests:

1. Markdown scan.
2. SQLite writes.
3. Retrieval.
4. Relay auth.
5. Gemini answer generation.

## Limitations

Current deliberate limits:

1. No embeddings yet.
2. No OCR for PNGs.
3. No Obsidian-specific parsing for frontmatter, tags, backlinks, or
   `[[wikilinks]]`.
4. No reranker.
5. No streaming output.
6. No watcher.

These are not hard problems. They are just not needed until the current version
misses real questions.

The first useful upgrade is probably embeddings. The second is parsing
frontmatter/tags/links into structured SQLite columns.

## Debugging Bad Answers

Bad answers usually come from one of three places:

1. The note was not indexed: run `python3 rag.py index`.
2. Retrieval picked the wrong chunks: lower or raise `--limit`, or inspect the
   chunk table directly with `sqlite3 vault-rag.sqlite3`.
3. The right chunks were retrieved but the model ignored them: tighten the prompt
   or use a stronger chat model.

Do not start by changing the model. First prove the right evidence is being sent
to the model.
