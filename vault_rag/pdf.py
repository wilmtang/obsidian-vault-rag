# Copyright (C) 2026 wilmtang <wilm.tang@outlook.com>
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Referenced-PDF ingestion: embedded text first, page-render OCR fallback.

Off by default. Set ``RAG_OCR_PDF=1`` (with ``RAG_OCR=1``, the master OCR switch)
to opt in. Text PDFs are read with poppler's ``pdftotext``; pages with little or
no embedded text — scanned pages — are rendered with ``pdftoppm`` and passed to
the image OCR engine. Both tools are system binaries (``brew install poppler``),
matching the tesseract path's binary-not-pip approach (OCR_PLAN O2). A broken or
encrypted PDF is warned about and skipped, not fatal: one bad attachment must not
abort a vault-wide index run.
"""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from vault_rag.ocr import normalize_ocr_text

# A page whose embedded text is shorter than this is treated as scanned and gets
# the render→OCR fallback; the longer of the two results wins (a scanned page
# often still carries a few stray glyphs of embedded text).
SCANNED_PAGE_MIN_CHARS = 32

# Render resolution for OCR'd pages: 200 dpi resolves print-size text without
# producing huge intermediate PNGs.
RENDER_DPI = 200


def pdf_enabled(env=None) -> bool:
    """Whether the indexer should also process referenced PDFs (RAG_OCR_PDF,
    default off). Effective only when RAG_OCR itself is on: scanned pages fall
    back to the image OCR engine, and poppler is an extra system dependency that
    image-OCR users should not suddenly need."""
    env = os.environ if env is None else env
    return (env.get("RAG_OCR_PDF") or "").strip().lower() not in ("", "0", "false", "no", "off")


def pdf_max_pages(env=None) -> int:
    """Per-PDF page cap (RAG_OCR_PDF_MAX_PAGES, default 100). A 500-page scanned
    book would otherwise dominate an index run's OCR and embedding cost; pages
    past the cap are skipped with a stderr note, never silently."""
    env = os.environ if env is None else env
    return int(env.get("RAG_OCR_PDF_MAX_PAGES") or 100)


class PdfError(Exception):
    """One PDF (or page) poppler could not process — encrypted, corrupt. The
    caller warns and skips it rather than aborting the whole index run."""


def require_poppler() -> None:
    """Fail fast with an install hint if poppler's binaries are missing, mirroring
    the tesseract engine's contract."""
    for binary in ("pdftotext", "pdftoppm"):
        if shutil.which(binary) is None:
            raise SystemExit(
                f"RAG_OCR_PDF=1 needs the `{binary}` binary on PATH "
                "(e.g. `brew install poppler`)."
            )


def _run_poppler(cmd: list[str]) -> bytes:
    run = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if run.returncode:
        detail = run.stderr.decode("utf-8", errors="replace").strip()
        raise PdfError(f"{cmd[0]} failed: {detail[:300]}")
    return run.stdout


def pdf_page_texts(path: Path) -> list[str]:
    """Embedded text of every page via one ``pdftotext`` call, split on the form
    feed it emits between pages. Raw text — normalization and the scanned-page
    decision happen in pdf_pages."""
    out = _run_poppler(["pdftotext", "-layout", str(path), "-"])
    pages = out.decode("utf-8", errors="replace").split("\f")
    # pdftotext terminates the last page with a form feed too; drop the artifact.
    if pages and not pages[-1].strip():
        pages.pop()
    return pages


def render_pdf_page(path: Path, page: int, out_dir: Path) -> Path:
    """Render one 1-based page to a PNG for the OCR engine. ``-singlefile`` pins
    the output name so no zero-padded-suffix guessing is needed."""
    root = out_dir / f"page-{page}"
    _run_poppler(
        ["pdftoppm", "-f", str(page), "-l", str(page), "-r", str(RENDER_DPI),
         "-png", "-singlefile", str(path), str(root)]
    )
    return root.with_suffix(".png")


def pdf_pages(
    path: Path, ocr_fn, max_pages: int | None = None, page_texts=None, render_page=None
) -> list[tuple[int, str]]:
    """Extract one PDF's useful text as ``[(1-based page, text)]``. Each page keeps
    its embedded text when it has enough; a page below SCANNED_PAGE_MIN_CHARS is
    rendered and OCR'd, keeping whichever result says more. Pages that end up
    empty are dropped (OCR_PLAN O3: do nothing for non-text). The extractors are
    injectable so the selftest exercises this offline, poppler-free."""
    page_texts = pdf_page_texts if page_texts is None else page_texts
    render_page = render_pdf_page if render_page is None else render_page
    max_pages = pdf_max_pages() if max_pages is None else max_pages
    try:
        texts = page_texts(path)
    except PdfError as exc:
        print(f"skipping pdf {path.name}: {exc}", file=sys.stderr)
        return []
    if len(texts) > max_pages:
        print(
            f"pdf {path.name}: indexing {max_pages} of {len(texts)} pages "
            "(raise RAG_OCR_PDF_MAX_PAGES to cover more)",
            file=sys.stderr,
        )
        texts = texts[:max_pages]
    pages: list[tuple[int, str]] = []
    with tempfile.TemporaryDirectory() as tmp:
        for page_no, raw in enumerate(texts, 1):
            text = normalize_ocr_text(raw)
            if len(text) < SCANNED_PAGE_MIN_CHARS:
                try:
                    ocr_text = ocr_fn(render_page(path, page_no, Path(tmp)))
                except PdfError as exc:
                    print(f"pdf {path.name} p.{page_no}: {exc}", file=sys.stderr)
                    ocr_text = ""
                if len(ocr_text) > len(text):
                    text = ocr_text
            if text:
                pages.append((page_no, text))
    return pages


def make_pdf_fn(ocr_fn):
    """Check poppler once and return ``callable(Path) -> [(page, text)]``. The
    indexer resolves this a single time per run and reuses it for every PDF,
    mirroring make_ocr_fn."""
    require_poppler()
    return lambda path: pdf_pages(Path(path), ocr_fn)
