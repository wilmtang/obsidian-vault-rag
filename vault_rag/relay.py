# Copyright (C) 2026 wilmtang <wilm.tang@outlook.com>
# SPDX-License-Identifier: AGPL-3.0-or-later
"""HTTP to the OpenAI-compatible relay: TLS, retries, streaming, embeddings."""

import json
import os
import ssl
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

from vault_rag.config import EMBED_MODEL, embed_config


def tls_context():
    """Prefer certifi when available; Apple Python often lacks a usable CA path."""
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return None


# Transient relay failures worth retrying: rate limits, gateway/overload 5xx,
# and Anthropic's 529 "overloaded". A single one of these otherwise kills a whole
# index backfill mid-run.
RETRY_STATUSES = {429, 500, 502, 503, 529}
# Seconds to wait before each retry; its length sets the extra-attempt count, so
# (1, 4) means up to three attempts total.
RETRY_BACKOFF = (1, 4)


def is_retryable_error(exc: BaseException) -> bool:
    """True for transient relay failures — retryable HTTP statuses and timeouts.
    A TLS cert-verification failure is not retryable (it falls back to curl)."""
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in RETRY_STATUSES
    if isinstance(exc, TimeoutError):
        return True
    if isinstance(exc, urllib.error.URLError):
        return isinstance(getattr(exc, "reason", None), TimeoutError)
    return False


def with_retries(attempt, backoff=RETRY_BACKOFF, sleep=time.sleep):
    """Call ``attempt`` up to ``len(backoff) + 1`` times, waiting ``backoff[i]``
    seconds before each retry. Non-retryable errors raise immediately; if every
    attempt fails, the last exception propagates unchanged."""
    for wait in backoff:
        try:
            return attempt()
        except Exception as exc:
            if not is_retryable_error(exc):
                raise
            sleep(wait)
    return attempt()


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

    def attempt():
        kwargs = {"context": tls_context()} if tls_context() else {}
        with urllib.request.urlopen(req, timeout=60, **kwargs) as res:
            return json.loads(res.read())

    try:
        return with_retries(attempt)
    except urllib.error.HTTPError as e:
        msg = e.read().decode("utf-8", errors="replace")
        raise SystemExit(f"Relay request failed: HTTP {e.code}: {msg[:500]}")
    except urllib.error.URLError as e:
        if not isinstance(getattr(e, "reason", None), ssl.SSLCertVerificationError):
            raise

    # ponytail: Apple Python may lack a CA bundle; curl uses macOS trust.
    # Pass the bearer token through a mode-600 temp file (`-H @file`) rather than
    # argv, so the secret is not visible to `ps` while the request runs.
    header_file = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", suffix=".hdr", delete=False
    )
    try:
        os.chmod(header_file.name, 0o600)
        header_file.write(f"Authorization: Bearer {api_key}\n")
        header_file.close()
        run = subprocess.run(
            [
                "curl",
                "-sS",
                "--fail-with-body",
                url,
                "-H",
                f"@{header_file.name}",
                "-H",
                "Content-Type: application/json",
                "--data-binary",
                "@-",
            ],
            input=body,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    finally:
        os.unlink(header_file.name)
    if run.returncode:
        raise SystemExit(run.stderr.decode("utf-8", errors="replace") or run.stdout[:500])
    return json.loads(run.stdout)


def _truthy(value: str) -> bool:
    return value.strip().lower() not in ("0", "false", "no", "off", "")


def stream_enabled() -> bool:
    """Whether `ask`/`chat` stream the answer token by token (RAG_STREAM, default on)."""
    return _truthy(os.environ.get("RAG_STREAM", "1"))


def sse_content(line: str) -> str | None:
    """Pull the text delta out of one OpenAI-style SSE ``data:`` line, or None for
    a comment, keepalive, ``[DONE]``, non-JSON, or a delta with no content."""
    if not line.startswith("data:"):
        return None
    payload = line[len("data:") :].strip()
    if not payload or payload == "[DONE]":
        return None
    try:
        obj = json.loads(payload)
    except json.JSONDecodeError:
        return None
    for choice in obj.get("choices", []):
        delta = (choice.get("delta") or {}).get("content")
        if delta:
            return delta
    return None


def post_stream(url: str, api_key: str, payload: dict, on_delta) -> str:
    """POST with ``stream: true`` and call ``on_delta(text)`` for each token delta,
    returning the full accumulated text. Retries the initial connection like
    ``post_json``; on the local-CA fallback it makes one buffered request and emits
    the whole answer at once (correct text, just not incremental)."""
    body = json.dumps({**payload, "stream": True}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    def attempt():
        kwargs = {"context": tls_context()} if tls_context() else {}
        return urllib.request.urlopen(req, timeout=120, **kwargs)

    try:
        res = with_retries(attempt)
    except urllib.error.HTTPError as e:
        msg = e.read().decode("utf-8", errors="replace")
        raise SystemExit(f"Relay request failed: HTTP {e.code}: {msg[:500]}")
    except urllib.error.URLError as e:
        if not isinstance(getattr(e, "reason", None), ssl.SSLCertVerificationError):
            raise
        # Local CA failure: fall back to a buffered request and emit it in one go.
        data = post_json(url, api_key, payload)
        text = data["choices"][0]["message"]["content"]
        on_delta(text)
        return text

    parts = []
    with res:
        for raw in res:
            delta = sse_content(raw.decode("utf-8", errors="replace").strip())
            if delta:
                parts.append(delta)
                on_delta(delta)
    return "".join(parts)


def embedding_input(path: str, heading: str, text: str) -> str:
    """Embed source location with text so note names and headings remain searchable."""
    bits = [path]
    if heading:
        bits.append(heading)
    bits.append(text)
    return "\n".join(bits)


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    base_url, api_key = embed_config()
    data = post_json(
        f"{base_url}/embeddings",
        api_key,
        {"model": EMBED_MODEL, "input": texts},
    )
    items = data["data"]
    if all("index" in item for item in items):
        items = sorted(items, key=lambda item: item["index"])
    vectors = [item["embedding"] for item in items]
    if len(vectors) != len(texts):
        raise SystemExit(f"Embedding count mismatch: expected {len(texts)}, got {len(vectors)}")
    return vectors
