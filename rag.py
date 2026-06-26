#!/usr/bin/env python3
import argparse
import hashlib
import json
import math
import os
import re
import ssl
import sqlite3
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path


# Defaults are user-local, but kept as ~/ paths so the repo does not bake in an
# absolute home directory. Path.expanduser() is required; pathlib does not expand
# ~ automatically.
DEFAULT_VAULT = Path(
    "~/Library/Mobile Documents/iCloud~md~obsidian/Documents/iCloud Vault"
).expanduser()
DEFAULT_RELAY_PROJECT = Path("~/Dev/gemini-vertex-relay").expanduser()
DEFAULT_DB = Path(__file__).with_name("vault-rag.sqlite3")
CHAT_MODEL = os.environ.get("RAG_CHAT_MODEL", "gemini-flash-3.5-high")
MAX_CHARS = int(os.environ.get("RAG_CHUNK_CHARS", "3200"))
OVERLAP = int(os.environ.get("RAG_CHUNK_OVERLAP", "300"))

# Tokenization is intentionally lexical, not semantic. It keeps words that matter
# for code notes, like c++, gpt-4.1, foo_bar, and shell flags.
TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_+#.-]*|[\u4e00-\u9fff]", re.I)
STOP = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "i",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "was",
    "what",
    "when",
    "where",
    "with",
}


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def tokens(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text) if t.lower() not in STOP]


def connect(db: Path) -> sqlite3.Connection:
    """Open the DB and create the tiny schema if this is the first run."""
    con = sqlite3.connect(db)
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS files (
          path TEXT PRIMARY KEY,
          hash TEXT NOT NULL
        )
        """
    )
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks (
          id TEXT PRIMARY KEY,
          path TEXT NOT NULL,
          heading TEXT,
          start_line INTEGER NOT NULL,
          end_line INTEGER NOT NULL,
          text TEXT NOT NULL
        )
        """
    )
    return con


def split_long(text: str, start_line: int):
    """Split one heading section without losing too much boundary context."""
    while len(text) > MAX_CHARS:
        cut = text.rfind("\n", 0, MAX_CHARS)
        if cut < MAX_CHARS // 2:
            cut = MAX_CHARS
        piece = text[:cut].strip()
        end_line = start_line + piece.count("\n")
        if piece:
            yield piece, start_line, end_line
        text = text[max(0, cut - OVERLAP) :].lstrip()
        start_line = max(start_line, end_line - OVERLAP // 80)
    if text.strip():
        yield text.strip(), start_line, start_line + text.count("\n")


def markdown_chunks(path: Path, rel: str):
    """Yield chunks with source metadata suitable for citation."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    heading = ""
    buf = []
    start = 1
    n = 0

    def flush(end_line: int):
        nonlocal buf, start, n
        text = "\n".join(buf).strip()
        if not text:
            buf = []
            return
        for piece, s, e in split_long(text, start):
            n += 1
            yield {
                "id": f"{rel}:{n}",
                "path": rel,
                "heading": heading,
                "start_line": s,
                "end_line": e,
                "text": piece,
            }
        buf = []
        start = end_line + 1

    for line_no, line in enumerate(lines, 1):
        if line.startswith("#") and buf:
            yield from flush(line_no - 1)
        if line.startswith("#"):
            heading = line.lstrip("#").strip()
            start = line_no
        buf.append(line)

    if buf:
        yield from flush(len(lines))


def index(vault: Path, db: Path) -> int:
    """Refresh the SQLite index, touching only files whose content hash changed."""
    con = connect(db)
    seen = set()
    changed = 0

    for path in sorted(vault.rglob("*.md")):
        rel = path.relative_to(vault).as_posix()
        seen.add(rel)
        text = path.read_text(encoding="utf-8", errors="replace")
        h = sha256(text)
        old = con.execute("SELECT hash FROM files WHERE path = ?", (rel,)).fetchone()
        if old and old[0] == h:
            continue

        # Delete and reinsert per file. That is simpler than diffing chunks and
        # cheap for this vault size.
        con.execute("DELETE FROM chunks WHERE path = ?", (rel,))
        for chunk in markdown_chunks(path, rel):
            con.execute(
                """
                INSERT INTO chunks (id, path, heading, start_line, end_line, text)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    chunk["id"],
                    chunk["path"],
                    chunk["heading"],
                    chunk["start_line"],
                    chunk["end_line"],
                    chunk["text"],
                ),
            )
        con.execute(
            "INSERT OR REPLACE INTO files (path, hash) VALUES (?, ?)",
            (rel, h),
        )
        changed += 1

    # Keep the DB honest when a note is deleted or renamed.
    old_paths = {r[0] for r in con.execute("SELECT path FROM files")}
    for rel in old_paths - seen:
        con.execute("DELETE FROM chunks WHERE path = ?", (rel,))
        con.execute("DELETE FROM files WHERE path = ?", (rel,))

    con.commit()
    return changed


def load_chunks(db: Path):
    """Load chunks and precompute lexical token counts for scoring."""
    con = connect(db)
    return [
        {
            "id": row[0],
            "path": row[1],
            "heading": row[2] or "",
            "start_line": row[3],
            "end_line": row[4],
            "text": row[5],
            # Include path and heading so exact note names can win even when the
            # body text is sparse.
            "tokens": Counter(
                tokens(
                    f"{row[1].replace('/', ' ').replace('.', ' ')} "
                    f"{row[2] or ''}\n{row[5]}"
                )
            ),
        }
        for row in con.execute(
            "SELECT id, path, heading, start_line, end_line, text FROM chunks"
        )
    ]


def search(db: Path, question: str, limit: int = 6):
    """Return the top lexical matches for a question."""
    docs = load_chunks(db)
    if not docs:
        return []

    q = Counter(tokens(question))
    if not q:
        return []

    df = Counter()
    for doc in docs:
        df.update(doc["tokens"].keys())

    # Small TF-IDF-style scorer. Good enough while the corpus is tiny; replace
    # this with embeddings when lexical misses become common.
    scored = []
    for doc in docs:
        score = 0.0
        for term, qtf in q.items():
            tf = doc["tokens"].get(term, 0)
            if not tf:
                continue
            idf = math.log((len(docs) + 1) / (df[term] + 0.5))
            score += (1 + math.log(tf)) * qtf * idf
        if score:
            scored.append((score, doc))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [doc for _, doc in scored[:limit]]


def read_relay_assignment(script: Path, name: str) -> str:
    """Read simple NAME="value" assignments from the existing relay script."""
    if not script.exists():
        return ""
    match = re.search(
        rf"^{re.escape(name)}=\"([^\"]+)\"",
        script.read_text(encoding="utf-8", errors="replace"),
        re.M,
    )
    return match.group(1) if match else ""


def relay_config() -> tuple[str, str]:
    """Resolve relay URL and key without copying secrets into this repo."""
    project = Path(os.environ.get("RELAY_PROJECT", DEFAULT_RELAY_PROJECT))
    script = project / "validate_billing_setup.sh"
    base_url = (
        os.environ.get("RAG_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or read_relay_assignment(script, "PROXY_URL")
    )
    api_key = (
        os.environ.get("LITELLM_MASTER_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or read_relay_assignment(script, "API_KEY")
    )
    if not base_url or not api_key:
        raise SystemExit(
            "Missing relay config. Set RAG_BASE_URL and LITELLM_MASTER_KEY, "
            "or keep ~/Dev/gemini-vertex-relay/validate_billing_setup.sh readable."
        )
    return base_url.rstrip("/"), api_key


def tls_context():
    """Prefer certifi when available; Apple Python often lacks a usable CA path."""
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return None


def post_json(url: str, api_key: str, payload: dict) -> dict:
    """POST JSON to the relay, falling back to curl only for local CA failures."""
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        kwargs = {"context": tls_context()} if tls_context() else {}
        with urllib.request.urlopen(req, timeout=60, **kwargs) as res:
            return json.loads(res.read())
    except urllib.error.HTTPError as e:
        msg = e.read().decode("utf-8", errors="replace")
        raise SystemExit(f"Relay request failed: HTTP {e.code}: {msg[:500]}")
    except urllib.error.URLError as e:
        if not isinstance(getattr(e, "reason", None), ssl.SSLCertVerificationError):
            raise

    # ponytail: Apple Python may lack a CA bundle; curl uses macOS trust.
    run = subprocess.run(
        [
            "curl",
            "-sS",
            "--fail-with-body",
            url,
            "-H",
            f"Authorization: Bearer {api_key}",
            "-H",
            "Content-Type: application/json",
            "--data-binary",
            "@-",
        ],
        input=body,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if run.returncode:
        raise SystemExit(run.stderr.decode("utf-8", errors="replace") or run.stdout[:500])
    return json.loads(run.stdout)


def chat(question: str, matches: list[dict]) -> str:
    """Ask the relay to answer using only the retrieved chunks."""
    base_url, api_key = relay_config()
    # Numbered context makes citations cheap: the model can cite [1], [2], etc.
    context = "\n\n".join(
        f"[{i}] {m['path']}:{m['start_line']}-{m['end_line']}\n{m['text']}"
        for i, m in enumerate(matches, 1)
    )
    payload = {
        "model": CHAT_MODEL,
        "temperature": 0.1,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Answer using only the provided vault context. "
                    "If the context is not enough, say so. Cite sources like [1]."
                ),
            },
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
    }
    data = post_json(f"{base_url}/chat/completions", api_key, payload)
    return data["choices"][0]["message"]["content"]


def ask(db: Path, question: str, limit: int) -> str:
    matches = search(db, question, limit)
    if not matches:
        raise SystemExit("No local chunks matched. Run `python rag.py index` first.")
    return chat(question, matches)


def selftest():
    """Minimal regression check for heading chunking and filename retrieval."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "Algorithms.md").write_text(
            "# Search\nBinary search halves a sorted list.\n\n# Graphs\nBFS uses a queue.\n",
            encoding="utf-8",
        )
        db = root / "test.sqlite3"
        assert index(root, db) == 1
        hit = search(db, "how does binary search work?", 1)[0]
        assert hit["heading"] == "Search"
        assert "halves" in hit["text"]
        assert search(db, "algorithms", 1)[0]["path"] == "Algorithms.md"


def main():
    parser = argparse.ArgumentParser(description="Tiny local RAG for the Obsidian vault.")
    parser.add_argument("--vault", type=Path, default=DEFAULT_VAULT)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("index")
    q = sub.add_parser("ask")
    q.add_argument("question", nargs="+")
    q.add_argument("--limit", type=int, default=6)
    sub.add_parser("selftest")
    args = parser.parse_args()

    if args.cmd == "index":
        changed = index(args.vault, args.db)
        count = connect(args.db).execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        print(f"indexed {changed} changed files, {count} chunks in {args.db}")
    elif args.cmd == "ask":
        print(ask(args.db, " ".join(args.question), args.limit))
    elif args.cmd == "selftest":
        selftest()
        print("ok")


if __name__ == "__main__":
    main()
