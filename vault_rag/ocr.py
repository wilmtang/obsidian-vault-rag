# Copyright (C) 2026 wilmtang <wilm.tang@outlook.com>
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pluggable local OCR: image bytes -> text, for the indexing pipeline.

Off by default. Set ``RAG_OCR=1`` to opt in. The engine is chosen by
``RAG_OCR_ENGINE`` (``auto`` | ``apple`` | ``tesseract``); ``auto`` prefers Apple
Vision (best free local quality on macOS) and falls back to the ``tesseract``
binary. Both engines are local — no image ever leaves the machine — which is the
whole reason OCR is optional rather than built in (see OCR_PLAN, O1/O2). The
engine functions import their heavy/native dependency lazily so importing this
module (and running the offline selftest) never needs ocrmac or tesseract.
"""

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path


def ocr_enabled(env=None) -> bool:
    """Whether the indexer should OCR embedded images (RAG_OCR, default off)."""
    env = os.environ if env is None else env
    return (env.get("RAG_OCR") or "").strip().lower() not in ("", "0", "false", "no", "off")


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def ocr_apple(path: Path) -> str:
    """OCR with Apple Vision via ocrmac (macOS only). Lazily imported so the
    dependency is needed only when this engine is actually used."""
    try:
        from ocrmac import ocrmac
    except ImportError:
        raise SystemExit(
            "RAG_OCR_ENGINE=apple needs the ocrmac package: `pip install ocrmac` (macOS only)."
        )
    # recognize() -> list of (text, confidence, bbox); keep just the text lines.
    annotations = ocrmac.OCR(str(path)).recognize()
    return "\n".join(text for text, *_ in annotations)


def ocr_tesseract(path: Path) -> str:
    """OCR by shelling out to the ``tesseract`` binary (``RAG_OCR_LANG``, default
    ``eng``). Calling the binary directly keeps the tesseract path pip-dependency
    free — just the system binary, no pytesseract/PIL — matching the project's
    minimal-deps ethos."""
    if shutil.which("tesseract") is None:
        raise SystemExit(
            "RAG_OCR_ENGINE=tesseract needs the `tesseract` binary on PATH "
            "(e.g. `brew install tesseract`)."
        )
    lang = os.environ.get("RAG_OCR_LANG", "eng")
    run = subprocess.run(
        ["tesseract", str(path), "stdout", "-l", lang],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if run.returncode:
        detail = run.stderr.decode("utf-8", errors="replace").strip()
        raise SystemExit(f"tesseract failed on {path}: {detail[:300]}")
    return run.stdout.decode("utf-8", errors="replace")


# Engine registry: name -> callable(Path) -> raw text. Adding an engine is one
# entry here plus a resolve_engine availability check.
ENGINES = {"apple": ocr_apple, "tesseract": ocr_tesseract}


def resolve_engine(env=None, platform=None, has_module=None, has_binary=None) -> str:
    """Return the OCR engine name to use. An explicit ``RAG_OCR_ENGINE`` wins;
    ``auto`` (the default) prefers Apple Vision on macOS and falls back to
    tesseract. The detectors are injectable so the selection logic is unit-tested
    offline without either engine actually installed."""
    env = os.environ if env is None else env
    platform = sys.platform if platform is None else platform
    has_module = _has_module if has_module is None else has_module
    has_binary = shutil.which if has_binary is None else has_binary

    choice = (env.get("RAG_OCR_ENGINE") or "auto").strip().lower() or "auto"
    if choice in ENGINES:
        return choice
    if choice != "auto":
        raise SystemExit(
            f"Unknown RAG_OCR_ENGINE {choice!r}; use auto, apple, or tesseract."
        )
    if platform == "darwin" and has_module("ocrmac"):
        return "apple"
    if has_binary("tesseract") is not None:
        return "tesseract"
    raise SystemExit(
        "OCR is on (RAG_OCR=1) but no engine is available. Install ocrmac "
        "(`pip install ocrmac`, macOS) or the tesseract binary, or set "
        "RAG_OCR_ENGINE explicitly."
    )


def normalize_ocr_text(text: str) -> str:
    """Trim OCR output to the text worth indexing: strip surrounding whitespace and
    collapse runs of blank lines. Returns ``""`` for a blank/non-text image so the
    caller can skip creating a chunk for it (OCR_PLAN O3: do nothing)."""
    lines = [line.rstrip() for line in (text or "").splitlines()]
    out: list[str] = []
    for line in lines:
        if not line and (not out or not out[-1]):
            continue  # drop leading and repeated blank lines
        out.append(line)
    return "\n".join(out).strip()


def make_ocr_fn(engine: str | None = None):
    """Resolve the engine once and return a ``callable(Path) -> str`` that OCRs an
    image and normalizes the result. The indexer resolves this a single time per
    run and reuses it for every image."""
    fn = ENGINES[engine or resolve_engine()]
    return lambda path: normalize_ocr_text(fn(Path(path)))


def ocr_image(path: Path) -> str:
    """OCR one image with the configured engine, returning normalized text (``""``
    for a blank/non-text image)."""
    return make_ocr_fn()(path)
