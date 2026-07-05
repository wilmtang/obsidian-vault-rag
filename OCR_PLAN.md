<!-- Copyright (C) 2026 wilmtang <wilm.tang@outlook.com> -->
<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# OCR Implementation Plan — vault-rag

Status: **proposal / not yet built.** OCR is currently a deliberate non-goal
(see README → Limitations). This document is the design for adding it, the
trade-offs, and the decisions that need an answer before implementation.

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

**In scope (v1):**

- Images *embedded* in notes via `![alt](path)` and Obsidian `![[image]]`.
- Common raster formats: `.png`, `.jpg`, `.jpeg`, `.webp`.
- Incremental OCR: only new/changed images are (re-)processed.

**Out of scope (v1), revisit later:**

- Loose/unreferenced image files in the vault.
- PDFs (text extraction + scanned-page OCR) — see Open Question O4.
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

---

## Phasing

- **Phase 1 — MVP (M):** `RAG_OCR=1`, single engine (likely Tesseract *or* Apple
  Vision per O1), embedded PNG/JPG only, `images` hash cache, OCR text as chunks
  (model per O5), image-aware citations. Selftest for `extract_image_refs` and
  the OCR-chunk plumbing with a stubbed engine (no real OCR in selftest).
- **Phase 2 — quality & breadth (M):** second engine, non-text handling (O3),
  loose images (O6).
- **Phase 3 — PDFs (M/L):** text-PDF extraction (pypdf/pdfplumber) + scanned-PDF
  page-render → OCR (O4).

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
- **OCR-only vs. describe** — pure OCR silently drops diagrams/photos with no
  text; an LLM can describe them but at cost and non-determinism.
- **Coverage vs. noise** — indexing loose/unreferenced images (icons, logos,
  UI screenshots) can pollute retrieval with junk text.

---

## Open questions (need a decision before building)

- **O1 — Default engine & locality.** Is a **local-only** requirement firm
  (rules out the vision-LLM path), or is a cloud multimodal model acceptable?
  What is the default engine — Tesseract (portable) or Apple Vision (this
  machine, higher quality)?
- **O2 — Dependency tolerance.** Which added dependency is least objectionable
  given the "boring, minimal-deps" ethos: a system `tesseract` binary, `pyobjc`,
  or "none, but requires a multimodal endpoint"?
- **O3 — Non-text images.** For images with little/no text (diagrams, photos),
  do nothing (OCR yields empty), or use a vision model to *describe* them so
  they're still retrievable?
- **O4 — PDFs.** In scope at all? If so, both text PDFs (extract) and scanned
  PDFs (render → OCR), or only one?
- **O5 — Chunk placement.** Attach OCR chunks to the **note** (context, model A)
  or treat each **image as its own document** (clean citation, model B)?
- **O6 — Loose images.** Index only images embedded in notes, or also
  unreferenced image files sitting in the vault?
- **O7 — Citation UX.** Is `note.md:120 (image: image-66.png)` enough, given an
  image can't be opened to a line? Should the citation carry the image path so a
  future viewer could open it?
- **O8 — Re-embed budget.** The first OCR pass adds embeddings for every image's
  text. Acceptable one-time cost, or should OCR be gated to a subset (e.g. a
  folder, or a size threshold) first?

## Recommendation

Start with a **Phase-1 MVP behind `RAG_OCR=1`**, engine pluggable with **Apple
Vision as the default on macOS and Tesseract as the portable fallback** (pending
O1/O2), using **data-model A** (attach to note) for better retrieval context, and
**embedded images only**. Defer PDFs and non-text description to later phases.
This delivers the headline value (searchable screenshots/photos) at ~M effort
without committing the core to a heavy dependency.
