<!-- Copyright (C) 2026 wilmtang <wilm.tang@outlook.com> -->
<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# OCR Implementation Plan — vault-rag

Status: **Phases 1 (MVP) and 3 (PDFs) shipped; Phase 2 not yet built.** OCR is
available behind `RAG_OCR=1` (off by default), and referenced-PDF indexing behind
`RAG_OCR_PDF=1` on top of it. This document is the design, the trade-offs, and
the decisions — the resolved open questions (O1/O3/O4/O5/O6/O7/O8) below record
what Phases 1 and 3 chose. Phase 2 (second engine, non-text describe, loose
images) remains a proposal.

Effort key: **S** < half a day · **M** ≈ 1–2 days · **L** > 2 days.

---

## Goal

Make text that lives *inside images* searchable. Today the indexer reads only
`.md` text, so screenshots, photos of printed/handwritten notes, diagram labels,
and scanned PDFs are invisible to retrieval. In this very vault, for example,
`engine-maintenance.md` embeds torque-spec photos
(`![437](./Attachments/image-66.png)`); a "banjo bolt torque" query only works
because the number also happens to be typed in the note. With OCR, the image
itself becomes evidence.

## Why this fits cleanly

The chunk abstraction does the heavy lifting: **OCR output is just more chunk
text.** Once an image's text is a row in `chunks`, it flows through the exact
same pipeline — embed → `vec_chunks` / `chunk_fts` → merge → rerank → cite →
`ask` / `mcp` — with **zero downstream changes**. All the new work is at the two
ends: getting text out of images (ingestion) and pointing citations back at them
(presentation).

```text
image  →  OCR engine  →  text  →  [existing chunk pipeline, unchanged]
```

## Scope

**In scope (shipped):**

- Images *embedded* in notes via `![alt](path)` and Obsidian `![[image]]`.
- Common raster formats: `.png`, `.jpg`, `.jpeg`, `.webp`.
- Incremental OCR: only new/changed images are (re-)processed.
- PDFs *referenced* in notes — embedded (`![[manual.pdf]]`) or plainly linked
  (`[[manual.pdf]]`, `[x](manual.pdf)`) — behind `RAG_OCR_PDF=1`: per-page
  embedded-text extraction (`pdftotext`), scanned pages rendered (`pdftoppm`)
  and OCR'd through the same engine, cached by byte hash in a `pdfs` table,
  cited as `note.md:42 (pdf: manual.pdf p.12)` (Phase 3, O4).

**Out of scope, revisit later:**

- Loose/unreferenced image or PDF files in the vault (O6).
- Describing non-text images (diagrams, photos) — see O3.

---

## Architecture

### Where each piece lands in the code

| Concern | Module | Change |
|---|---|---|
| Extract image refs from a note | `vault_rag/text.py` | New `extract_image_refs(text)` — mirrors `extract_wikilinks` (fence-aware, resolves attachment paths). |
| OCR an image → text | `vault_rag/ocr.py` (new) | `ocr_image(path) -> str`, pluggable by engine. |
| Cache + incremental | `vault_rag/db.py` + `vault_rag/index.py` | New `images` table (path, hash, note_path); OCR only when an image's byte-hash is new/changed. |
| Store OCR as chunks | `vault_rag/index.py` | Reuse `markdown_chunks`/`split_long` on the OCR text; insert as `chunks` rows. |
| Citations for images | `vault_rag/logs.py`, `vault_rag/generate.py`, `vault_rag/mcp_server.py` | Render an image source as `note.md (image: img.png)` instead of a bare line range. |
| Config | `vault_rag/config.py` | `RAG_OCR`, `RAG_OCR_ENGINE`, engine-specific vars. |

### Incremental model (the important detail)

Images must be hash-tracked **independently of their note**. A note can be
unchanged (and therefore hash-skipped by `index`) while an image it embeds has
been replaced. So, on every index run — exactly like the wikilink refresh that
already runs regardless of the hash-skip — the indexer will:

1. Resolve the note's embedded image paths.
2. `sha256` each image's bytes; look it up in the new `images` table.
3. If new or changed: OCR it, (re)write its chunks, update `images`.
4. If unchanged: leave its chunks in place.

Because chunk ids are already content hashes (`sha256(path + heading + text)`),
re-OCR that yields identical text reuses the stored embedding for free (the P3-1
embedding-preservation path); only genuinely changed image text re-embeds.

### Data model options

**Where do OCR chunks live?** Two models, and this is a real fork (O5):

- **(A) Attach to the note** — `chunks.path = note.md`, `heading = image
  filename`, `start_line` = the embed's line. Keeps the image's text in the
  surrounding topical context of the note (usually better retrieval). Citation:
  `note.md:120 (image: image-66.png)`.
- **(B) Image as its own document** — `chunks.path = Attachments/image-66.png`,
  `start_line = 1`. Cleaner separation and a direct citation to the image, but
  loses the note context and cites a file you can't open to a line.

Either way, add an `images(path TEXT PRIMARY KEY, hash TEXT, note_path TEXT)`
table for the incremental cache. Deletion handling extends the existing
`old_paths - seen` cleanup in `index()`.

---

## OCR engine trade-offs

| Engine | Quality | Local? | Cost | New dependency | Notes |
|---|---|---|---|---|---|
| **Tesseract** (`pytesseract`) | Medium; weak on handwriting/low-res | Yes | Free | `tesseract` **binary** + a pip pkg | Ubiquitous, simplest to reason about. |
| **Apple Vision** (`ocrmac` / `VNRecognizeTextRequest`) | High | Yes, **macOS only** | Free | `pyobjc` / `ocrmac` | Best free local quality; not portable. |
| **Vision LLM** (multimodal endpoint) | Highest; can also *describe* non-text images | No (API call) | Per-image tokens | None new **if** the configured endpoint is multimodal | Handles diagrams, handwriting, layout; not local; costs money. |
| **EasyOCR / PaddleOCR** | High | Yes | Free | Heavy ML stack (`torch`, models) | Big install; overkill for a "boring" tool. |

The tension: every option **breaks the "stdlib + `sqlite-vec`" minimalism** that
is the project's stated design value. That is the actual reason OCR is a non-goal
today — not difficulty. A pluggable `RAG_OCR_ENGINE` keeps the core dependency
list unchanged for users who don't opt in.

### Dependency weight, concretely

The EasyOCR/PaddleOCR "heavy" label is worth quantifying, because it is the whole
reason they rank last. The weight is the **deep-learning framework**, not the OCR
logic or the models (sizes approximate, version-dependent):

- **EasyOCR** pulls in **PyTorch** (`torch` + `torchvision`), plus `opencv`,
  `scikit-image`, `scipy`, `numpy`, `shapely`, `pyclipper`. Installed footprint
  **~1.5–2.5 GB**, dominated by torch; on Linux x86 a default `pip install torch`
  also drags in NVIDIA CUDA libs unless the CPU-only wheel is pinned. Detection +
  recognition models download on first run (~90–180 MB).
- **PaddleOCR** pulls in **PaddlePaddle**, plus `opencv`, `shapely`, `pyclipper`.
  Installed footprint **~1–1.5 GB**. Its *models* are genuinely tiny (the PP-OCR
  mobile det+rec models are a few MB combined) — the framework is the weight.
  Historically the rougher install on Apple Silicon / macOS ARM.

For scale: Tesseract adds tens of MB (system binary + a tiny pip shim), and Apple
Vision adds ~nothing (built into macOS). So these two are **1–2 orders of
magnitude heavier** than the other local options, and a `torch`/`paddlepaddle`
dependency is larger than this repo's entire current dependency tree combined.
They only earn their weight for high-quality **local** OCR on **Linux** (no Apple
Vision) when a cloud vision-LLM is ruled out by O1.

---

## Phasing

- **Phase 1 — MVP (M): _done._** `RAG_OCR=1`, pluggable engine
  (`RAG_OCR_ENGINE=auto|apple|tesseract`; auto = Apple Vision then the tesseract
  binary, per O1), embedded PNG/JPG/JPEG/WEBP only, per-note `images` hash cache
  (byte-hash → OCR only new/changed images; a dirty image re-chunks its note),
  OCR text as chunks attached to the note (model A, per O5), and image-aware
  citations `note.md:line (image: file.png)`. Non-text images are recorded but
  produce no chunk (O3). Selftest covers `extract_image_refs`, engine selection,
  and the incremental OCR-chunk plumbing with a stubbed engine (no real OCR, no
  relay). Lives in `vault_rag/ocr.py` plus `text.py`/`index.py`/`db.py` hooks.
- **Phase 2 — quality & breadth (M):** second engine, non-text handling (O3),
  loose images (O6).
- **Phase 3 — PDFs (M): _done._** `RAG_OCR_PDF=1` (a second opt-in on top of
  `RAG_OCR=1`), covering *referenced* PDFs only — embeds and plain links both
  count, since linking is the common Obsidian idiom for PDFs. Text-first:
  one `pdftotext` call per PDF yields per-page embedded text; a page under
  `SCANNED_PAGE_MIN_CHARS` is rendered by `pdftoppm` and fed to the existing
  image OCR engine, keeping whichever result says more (mixed text/scanned PDFs
  work per page). Poppler system binaries instead of a pypdf pip dependency,
  mirroring the tesseract path (O2). Incremental via a `pdfs` table (byte hash +
  cached per-page JSON text); a dirty PDF re-chunks its note. Pages become
  chunks under the note (model A) with heading `file.pdf p.N`; the existing
  `image_path` column carries an Obsidian-style `#page=N` anchor, so retrieval,
  logs, and MCP needed zero schema changes and citations render as
  `note.md:42 (pdf: manual.pdf p.12)`. `RAG_OCR_PDF_MAX_PAGES` (default 100)
  caps runaway scanned books with a stderr note; broken/encrypted PDFs warn and
  skip instead of aborting the run. Lives in `vault_rag/pdf.py` plus
  `text.py`/`index.py`/`db.py`/`logs.py` hooks; selftest covers extraction,
  the scanned-page fallback, incremental plumbing, and citations offline
  (stub `pdf_fn`, no poppler).

## Verification

- **Selftest:** `extract_image_refs` parsing (embeds inside/outside fences,
  Obsidian `![[...]]`, attachment resolution); the incremental hash-skip logic;
  the citation formatter — all with a **stub OCR function**, so selftest stays
  offline and engine-free.
- **Live smoke:** a mini-vault with one note + one image containing known text;
  `index` then `search` for that text; confirm the hit cites the image.
- **Eval:** add a couple of image-answerable questions to `evals/questions.jsonl`
  (e.g. the torque-spec case) once OCR is on; confirm hit-rate/MRR hold.
- **Cost note:** the first OCR pass embeds all new image text — a one-time
  backfill, same shape as the initial index.

---

## Trade-offs summary

- **Dependency weight vs. quality vs. locality.** Tesseract = portable but
  mediocre; Apple Vision = great but macOS-only; vision-LLM = best but non-local
  and paid. There is no option that is simultaneously portable, high-quality,
  free, and dependency-light. Pluggable engine defers the choice to the user.
- **Note context vs. clean citation** (data-model A vs. B).
- **OCR-only vs. describe vs. hybrid** — pure OCR silently drops diagrams/photos
  with no text; a vision model can describe them but at cost, non-determinism, and
  hallucination risk (false "evidence" in a grounded-citation system); a hybrid
  (OCR first, describe only when OCR returns empty) caps the vision cost to the
  genuinely non-textual images. Description *can* run locally, but only by taking
  on dependency weight + hardware + lower quality — there is no Apple-Vision-grade
  free local captioner (see O3).
- **Coverage vs. noise** — indexing loose/unreferenced images (icons, logos,
  UI screenshots) can pollute retrieval with junk text.

---

## Open questions (need a decision before building)

- **O1 — Default engine & locality.** Is a **local-only** requirement firm
  (rules out the vision-LLM path), or is a cloud multimodal model acceptable?
  What is the default engine — Tesseract (portable) or Apple Vision (this
  machine, higher quality)?
  - should be local only, use apple vision first, but if not use tesseract
- **O2 — Dependency tolerance.** Which added dependency is least objectionable
  given the "boring, minimal-deps" ethos: a system `tesseract` binary, `pyobjc`,
  or "none, but requires a multimodal endpoint"?
- **O3 — Non-text images.** For images with little/no text (diagrams, photos),
  there are three options, not two:
  1. **Do nothing** — OCR yields empty, the image is dropped from retrieval
     (deterministic, free, local, but silently invisible).
  2. **Describe always** — a vision model captions every image so photos/diagrams
     become retrievable, at the cost of per-image tokens, non-determinism (the
     caption varies run-to-run → new chunk id → re-embed), and hallucination risk.
  3. **Hybrid** — run cheap local OCR first, fall back to vision-describe only
     when OCR returns below-threshold text. Text-heavy screenshots stay
     local/free/deterministic; only genuinely non-textual images pay the vision
     cost. Best cost/blast-radius trade if description is wanted at all.

  **Locality caveat (interacts with O1).** "Describe" is *not* inherently
  cloud-only, but unlike OCR there is **no free/zero-dependency local option**:
  Apple Vision does OCR, not captioning. Local description means either a running
  Ollama/llama.cpp serving a multi-GB VLM (moondream, llava, qwen2.5-vl) pointed
  at via the existing OpenAI-compatible endpoint, or an in-process captioner
  (BLIP-2/moondream) that reintroduces the `torch` weight above — and both
  hallucinate more than a frontier cloud model. Since O1 is now **local-only**,
  the cheap high-quality cloud-describe path is ruled out; describe would require
  taking on that local-VLM dependency + hardware, so the pragmatic v1 answer is
  **do nothing** (option 1), deferring hybrid/describe until a local VLM is worth
  the weight.
- **O4 — PDFs.** In scope at all? If so, both text PDFs (extract) and scanned
  PDFs (render → OCR), or only one?
  - **Resolved (Phase 3): both, decided per page.** Embedded text is extracted
    first; only pages with little/no text pay the render→OCR cost. Referenced
    PDFs only (consistent with O6) — but unlike images, plain links count as
    references, because PDFs are usually linked rather than embedded.
- **O5 — Chunk placement.** Attach OCR chunks to the **note** (context, model A)
  or treat each **image as its own document** (clean citation, model B)?
- **O6 — Loose images.** Index only images embedded in notes, or also
  unreferenced image files sitting in the vault?
  - hsould be only referenced images
- **O7 — Citation UX.** Is `note.md:120 (image: image-66.png)` enough, given an
  image can't be opened to a line? Should the citation carry the image path so a
  future viewer could open it?
  - implement the easiest
- **O8 — Re-embed budget.** The first OCR pass adds embeddings for every image's
  text. Acceptable one-time cost, or should OCR be gated to a subset (e.g. a
  folder, or a size threshold) first?
  - acceptable

## Recommendation

Start with a **Phase-1 MVP behind `RAG_OCR=1`**, engine pluggable with **Apple
Vision as the default on macOS and Tesseract as the portable fallback** (pending
O1/O2), using **data-model A** (attach to note) for better retrieval context, and
**embedded images only**. Defer PDFs and non-text description to later phases.
This delivers the headline value (searchable screenshots/photos) at ~M effort
without committing the core to a heavy dependency.
