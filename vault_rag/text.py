# Copyright (C) 2026 wilmtang <wilm.tang@outlook.com>
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Markdown text processing: chunking, frontmatter, tags, wikilinks, tokenizing."""

import hashlib
import json
import os
import re
import urllib.parse
from pathlib import Path

from vault_rag.config import MAX_CHARS, OVERLAP, STOP_WORDS


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    """Content hash of raw bytes, for tracking image files independently of notes."""
    return hashlib.sha256(data).hexdigest()


def chunk_id(path: str, heading: str, text: str) -> str:
    """Content-addressed chunk id. Because it hashes only path + heading + text, a
    chunk keeps its id when unrelated parts of the note change, so query_matches
    and eval ``expected_chunk_ids`` stay meaningful and a forced reindex can reuse
    the stored embedding for any chunk whose text did not change."""
    return sha256("\n".join([path, heading or "", text]))[:16]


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


def fence_token(line: str) -> str | None:
    """Return the fence marker (```` ``` ```` or ``~~~``) if this line opens or closes
    a fenced code block, else None. Info strings after the marker are ignored."""
    stripped = line.strip()
    if stripped.startswith("```"):
        return "```"
    if stripped.startswith("~~~"):
        return "~~~"
    return None


def is_heading(line: str) -> bool:
    """A real ATX heading: 1-6 leading ``#`` then whitespace. Excludes ``#include``,
    ``#define``, ``#fff``, and bare ``#`` — none of which are Markdown headings."""
    return re.match(r"^#{1,6}\s", line) is not None


def strip_code_fences(text: str) -> str:
    """Drop fenced code blocks so their ``#`` lines are not mistaken for headings or
    Obsidian tags. State toggles on lines whose stripped text opens/closes a fence."""
    out = []
    in_fence = False
    fence_marker = ""
    for line in text.splitlines():
        token = fence_token(line)
        if in_fence:
            if token == fence_marker:
                in_fence = False
                fence_marker = ""
            continue
        if token:
            in_fence = True
            fence_marker = token
            continue
        out.append(line)
    return "\n".join(out)


def split_frontmatter(lines: list[str]) -> tuple[list[str], int]:
    """If the note opens with a YAML ``---`` block, return its inner lines and the
    1-based line number where the body begins (so citations still point at real
    file lines). No/unterminated frontmatter returns ``([], 1)``."""
    if not lines or lines[0].strip() != "---":
        return [], 1
    for i in range(1, len(lines)):
        if lines[i].strip() in ("---", "..."):
            return lines[1:i], i + 2
    return [], 1


def clean_tag(raw: str) -> str:
    """Normalize one frontmatter tag value: drop quotes, a leading ``#``, spaces."""
    return raw.strip().strip("\"'").lstrip("#").strip()


def frontmatter_tags(fm_lines: list[str]) -> list[str]:
    """Parse ``tags:`` from a YAML frontmatter block, stdlib only. Supports a flow
    list (``tags: [a, b]``), a block list (``tags:`` then indented ``- a`` lines),
    and a bare scalar (``tags: a``). Other keys' block lists are ignored."""
    tags: list[str] = []
    i = 0
    while i < len(fm_lines):
        stripped = fm_lines[i].strip()
        if stripped.startswith("tags:"):
            rest = stripped[len("tags:") :].strip()
            if rest.startswith("["):
                tags.extend(clean_tag(t) for t in rest.strip("[]").split(","))
            elif rest:
                tags.append(clean_tag(rest))
            else:
                j = i + 1
                while j < len(fm_lines) and fm_lines[j].strip().startswith("- "):
                    tags.append(clean_tag(fm_lines[j].strip()[2:]))
                    j += 1
                i = j - 1
        i += 1
    return sorted({t for t in tags if t})


def strip_frontmatter(text: str) -> str:
    """Return the note text with a leading YAML frontmatter block removed."""
    lines = text.splitlines()
    _, body_start = split_frontmatter(lines)
    return "\n".join(lines[body_start - 1 :]) if body_start > 1 else text


def markdown_chunks(path: Path, rel: str):
    """Yield chunks with source metadata suitable for citation."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    # Drop a leading YAML frontmatter block so it does not pollute the first
    # chunk's text (and embedding); citations still use real file line numbers.
    _, body_start = split_frontmatter(lines)
    heading = ""
    buf = []
    start = body_start
    in_fence = False
    fence_marker = ""

    def flush(end_line: int):
        nonlocal buf, start
        text = "\n".join(buf).strip()
        if not text:
            buf = []
            return
        for piece, s, e in split_long(text, start):
            yield {
                "id": chunk_id(rel, heading, piece),
                "path": rel,
                "heading": heading,
                "start_line": s,
                "end_line": e,
                "text": piece,
            }
        buf = []
        start = end_line + 1

    for line_no, line in enumerate(lines[body_start - 1 :], body_start):
        token = fence_token(line)
        if in_fence:
            if token == fence_marker:
                in_fence = False
                fence_marker = ""
            buf.append(line)
            continue
        if token:
            in_fence = True
            fence_marker = token
            buf.append(line)
            continue
        # Only real headings outside code fences start a new chunk. A shell
        # comment or ``#include`` inside a fence must not split the section.
        if is_heading(line) and buf:
            yield from flush(line_no - 1)
        if is_heading(line):
            heading = line.lstrip("#").strip()
            start = line_no
        buf.append(line)

    if buf:
        yield from flush(len(lines))


def excluded_dirs() -> set[str]:
    """Folder names to skip when indexing, from RAG_EXCLUDE (comma-separated)."""
    return {d.strip() for d in os.environ.get("RAG_EXCLUDE", "").split(",") if d.strip()}


def is_hidden_or_excluded(rel: Path, exclude: set[str]) -> bool:
    """True if any path component is a dot-directory (``.obsidian``, ``.trash``,
    ``.git``) or an explicitly excluded folder name."""
    return any(part.startswith(".") or part in exclude for part in rel.parts)


def extract_tags(text: str) -> list[str]:
    # Strip fenced code first so ``#include`` / ``#define`` / CSS ``#fff`` inside
    # code blocks are not harvested as Obsidian tags.
    cleaned = strip_code_fences(text)
    return sorted(set(re.findall(r"(?<![\w`])#([A-Za-z][A-Za-z0-9_/-]*)", cleaned)))


def extract_wikilinks(text: str) -> list[str]:
    """Extract Obsidian ``[[Target]]`` / ``[[Target|alias]]`` / ``[[Target#heading]]``
    link targets. Code fences are stripped first, and array-literal false positives
    (``[[1,3]]``, ``[[r0, c0]]``) are dropped by requiring a letter and no comma."""
    cleaned = strip_code_fences(text)
    targets = []
    for raw in re.findall(r"\[\[([^\]]+)\]\]", cleaned):
        target = raw.split("|", 1)[0].split("#", 1)[0].strip()
        if target and "," not in target and re.search(r"[A-Za-z]", target):
            targets.append(target)
    return sorted(set(targets))


# Raster formats OCR can read; an embed with any other extension (e.g. .svg,
# .gif) is not treated as an embeddable image for OCR (see OCR_PLAN scope).
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")

# PDF references get their own ingestion path: embedded-text extraction plus
# scanned-page OCR (OCR_PLAN Phase 3).
PDF_EXTS = (".pdf",)

# Embed targets: ``![alt](target)`` (Markdown) or ``![[target]]`` (Obsidian).
_MD_EMBED = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
_WIKI_EMBED = re.compile(r"!\[\[([^\]|#\n]+)")
# Plain-link targets: the same shapes without the leading ``!``. Only PDF
# extraction uses these — see extract_pdf_refs.
_MD_LINK = re.compile(r"(?<!!)\[[^\]]*\]\(([^)]+)\)")
_WIKI_LINK = re.compile(r"(?<!!)\[\[([^\]|#\n]+)")


def _clean_ref(raw: str, exts: tuple[str, ...]) -> str | None:
    """Normalize one raw link/embed target to a vault-relative file ref with an
    expected extension, or None for a remote URL or another format. Strips a
    Markdown title, angle brackets, an Obsidian ``#page=N``/heading anchor,
    URL-encoding, and a leading ``./``."""
    ref = raw.strip()
    if ref.startswith("<"):
        ref = ref[1:].split(">", 1)[0]
    else:
        # Markdown allows a title: ``![alt](path "title")`` — keep only the path.
        ref = re.split(r"\s", ref, 1)[0]
    # Split the anchor before URL-decoding so an encoded ``%23`` in a filename is
    # not mistaken for one; Obsidian writes anchors literally (``file.pdf#page=3``).
    ref = ref.split("#", 1)[0]
    ref = urllib.parse.unquote(ref).strip()
    if not ref or "://" in ref:  # skip http(s):// and other remote schemes
        return None
    if not ref.lower().endswith(exts):
        return None
    return ref[2:] if ref.startswith("./") else ref


def _extract_refs(text: str, patterns, exts: tuple[str, ...]) -> list[tuple[str, int]]:
    """Shared fence-aware scan behind extract_image_refs / extract_pdf_refs: match
    each pattern line by line outside fenced code blocks (so a path in a code
    sample is not indexed), keeping 1-based line numbers so a derived chunk can
    cite the reference's location in the note."""
    refs: list[tuple[str, int]] = []
    in_fence = False
    fence_marker = ""
    for line_no, line in enumerate(text.splitlines(), 1):
        token = fence_token(line)
        if in_fence:
            if token == fence_marker:
                in_fence = False
                fence_marker = ""
            continue
        if token:
            in_fence = True
            fence_marker = token
            continue
        for pattern in patterns:
            for raw in pattern.findall(line):
                ref = _clean_ref(raw, exts)
                if ref:
                    refs.append((ref, line_no))
    return refs


def extract_image_refs(text: str) -> list[tuple[str, int]]:
    """Extract embedded raster-image references with their 1-based line numbers, in
    document order. Handles Markdown ``![alt](path)`` and Obsidian ``![[image]]``
    embeds; skips remote URLs and non-raster formats. Plain links to images do not
    count — an image that is not embedded is rarely note content."""
    return _extract_refs(text, (_MD_EMBED, _WIKI_EMBED), IMAGE_EXTS)


def extract_pdf_refs(text: str) -> list[tuple[str, int]]:
    """Extract referenced-PDF targets with their 1-based line numbers, in document
    order. Unlike images, plain links count too (``[[manual.pdf]]``,
    ``[manual](manual.pdf)``): linking rather than embedding is the common Obsidian
    idiom for PDFs, and either form is a deliberate reference — only referenced
    PDFs are ever indexed, never loose files (OCR_PLAN O4/O6). A ``#page=N``
    anchor is stripped from the target."""
    return _extract_refs(text, (_MD_EMBED, _WIKI_EMBED, _MD_LINK, _WIKI_LINK), PDF_EXTS)


def encode_tags(tags: list[str]) -> str:
    return json.dumps(tags, separators=(",", ":"))


def decode_tags(raw: str | None) -> list[str]:
    return json.loads(raw) if raw else []


def chunk_metadata(rel: str, text: str, mtime: float) -> dict:
    folder, _, filename = rel.rpartition("/")
    fm_lines, _ = split_frontmatter(text.splitlines())
    tags = sorted(set(extract_tags(strip_frontmatter(text))) | set(frontmatter_tags(fm_lines)))
    return {
        "folder": folder,
        "filename": filename or rel,
        "tags": encode_tags(tags),
        "modified_at": int(mtime),
    }


def keyword_terms(text: str) -> list[str]:
    return [
        term.lower()
        for term in re.findall(r"[A-Za-z0-9_/-]+", text)
        if len(term) > 1 and term.lower() not in STOP_WORDS
    ]


def fts_query(text: str) -> str:
    terms = keyword_terms(text)
    return " OR ".join(f'"{term}"' for term in terms)
