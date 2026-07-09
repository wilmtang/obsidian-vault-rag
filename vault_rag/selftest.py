# Copyright (C) 2026 wilmtang <wilm.tang@outlook.com>
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline regression check exercising every module."""

import datetime
import ssl
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from vault_rag.config import SHARED_KEY_VARS, SHARED_URL_VARS, resolve_endpoint
from vault_rag.text import (
    IMAGE_EXTS,
    PDF_EXTS,
    chunk_id,
    chunk_metadata,
    extract_image_refs,
    extract_pdf_refs,
    extract_tags,
    extract_wikilinks,
    frontmatter_tags,
    fts_query,
    is_heading,
    is_hidden_or_excluded,
    keyword_terms,
    markdown_chunks,
    split_frontmatter,
)
from vault_rag.db import connect
from vault_rag.ocr import (
    ENGINES,
    make_ocr_fn,
    normalize_ocr_text,
    ocr_enabled,
    resolve_engine,
)
from vault_rag.pdf import PdfError, pdf_enabled, pdf_max_pages, pdf_pages
from vault_rag.relay import _truthy, is_retryable_error, sse_content, with_retries
from vault_rag.retrieval import (
    LINK_BOOST,
    RERANK_FS_WEIGHT,
    RERANK_RECENCY_WEIGHT,
    apply_link_boost,
    fts_search,
    like,
    merge_matches,
    metadata_matches,
    minmax_norm,
    no_match_message,
    parse_since,
    rank_by_embedding,
    rerank_matches,
    resolve_links,
)
from vault_rag.index import (
    build_attachment_index,
    note_images_dirty,
    note_pdfs_dirty,
    rebuild_fts,
    resolve_attachment_ref,
    resolve_note_images,
    resolve_note_pdfs,
    sync_note_images,
    sync_note_pdfs,
)
from vault_rag.logs import (
    format_citation,
    format_query_detail,
    format_search_results,
    log_query,
    query_detail,
    snippet,
)
from vault_rag.generate import (
    chat_messages,
    conversation_query,
    format_context,
    sources_markdown,
)
from vault_rag.evals import eval_hit, eval_metrics, first_hit_rank
from vault_rag.mcp_server import format_mcp_matches, mcp_handle
from vault_rag.schedule import cron_line, launchd_plist, parse_hhmm


def selftest():
    """Minimal regression check for chunking, schema migration, and vector ranking."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        note = root / "Algorithms.md"
        note.write_text(
            "# Search\nBinary search halves a sorted list.\n\n# Graphs\nBFS uses a queue.\n",
            encoding="utf-8",
        )
        db = root / "test.sqlite3"
        con = connect(db)
        cols = {row[1] for row in con.execute("PRAGMA table_info(chunks)")}
        assert {"embedding", "embedding_model"} <= cols
        query_cols = {row[1] for row in con.execute("PRAGMA table_info(queries)")}
        assert {"question", "retrieval_question", "answer", "latency_ms"} <= query_cols
        pdf_cols = {row[1] for row in con.execute("PRAGMA table_info(pdfs)")}
        assert {"note_path", "path", "hash", "pages"} <= pdf_cols
        chunks = list(markdown_chunks(note, "Algorithms.md"))
        assert chunks[0]["heading"] == "Search"
        assert "halves" in chunks[0]["text"]
        # Fence-aware chunking: a ``#`` line inside a code fence is not a heading
        # and must not split the section (P0-1).
        fenced = root / "Fenced.md"
        fenced.write_text(
            "# Real Heading\n"
            "Intro line.\n"
            "```sh\n"
            "# shell comment, not a heading\n"
            "#include <stdio.h>\n"
            "echo hi\n"
            "```\n"
            "More text after the fence.\n",
            encoding="utf-8",
        )
        fenced_chunks = list(markdown_chunks(fenced, "Fenced.md"))
        assert len(fenced_chunks) == 1
        assert fenced_chunks[0]["heading"] == "Real Heading"
        assert "shell comment" in fenced_chunks[0]["text"]
        assert not is_heading("#include <stdio.h>")
        assert is_heading("## Real Heading")
        # P2-3: a leading YAML frontmatter block is stripped from chunk text, its
        # tags are parsed, and body citations keep real file line numbers.
        fm_note = root / "Clip.md"
        fm_note.write_text(
            "---\n"
            'title: "A Clip"\n'
            "author:\n"
            '  - "[[Someone]]"\n'
            "tags:\n"
            '  - "clippings"\n'
            "  - reading\n"
            "---\n"
            "# Body Heading\n"
            "The actual note content.\n",
            encoding="utf-8",
        )
        fm_chunks = list(markdown_chunks(fm_note, "Clip.md"))
        assert len(fm_chunks) == 1
        assert fm_chunks[0]["heading"] == "Body Heading"
        assert "title:" not in fm_chunks[0]["text"]
        assert "The actual note content." in fm_chunks[0]["text"]
        assert fm_chunks[0]["start_line"] == 9  # frontmatter is lines 1-8; body at 9
        fm_text = fm_note.read_text(encoding="utf-8")
        assert frontmatter_tags(split_frontmatter(fm_text.splitlines())[0]) == [
            "clippings",
            "reading",
        ]
        assert "clippings" in chunk_metadata("Clip.md", fm_text, 0)["tags"]
        # Flow-list and scalar tag forms, and author's block list is not harvested.
        assert frontmatter_tags(["tags: [a, b, c]"]) == ["a", "b", "c"]
        assert frontmatter_tags(["tags: solo"]) == ["solo"]
        assert split_frontmatter(["no frontmatter here"]) == ([], 1)
        # An unterminated block is treated as ordinary content, not eaten.
        assert split_frontmatter(["---", "title: x", "body"]) == ([], 1)
        # P3-1: content-hash chunk ids are deterministic and depend on all three
        # of path, heading, and text.
        cid = chunk_id("A.md", "Search", "Binary search halves a list.")
        assert cid == chunk_id("A.md", "Search", "Binary search halves a list.")
        assert len(cid) == 16
        assert cid != chunk_id("A.md", "Graphs", "Binary search halves a list.")
        assert cid != chunk_id("B.md", "Search", "Binary search halves a list.")
        assert cid != chunk_id("A.md", "Search", "Binary search halves a sorted list.")
        # The id follows content, not position: adding a section above leaves the
        # unchanged sections' ids intact (so their embeddings survive a re-chunk).
        stable = root / "Stable.md"
        stable.write_text("# One\nAlpha content.\n\n# Two\nBeta content.\n", encoding="utf-8")
        before = {c["heading"]: c["id"] for c in markdown_chunks(stable, "Stable.md")}
        stable.write_text(
            "# Zero\nNew top section.\n\n# One\nAlpha content.\n\n# Two\nBeta content.\n",
            encoding="utf-8",
        )
        after = {c["heading"]: c["id"] for c in markdown_chunks(stable, "Stable.md")}
        assert before["One"] == after["One"] and before["Two"] == after["Two"]
        assert "Zero" in after
        # Hidden/excluded directories are skipped by the index scan (P0-2).
        (root / ".trash").mkdir()
        (root / ".trash" / "deleted.md").write_text("# Deleted\nold\n", encoding="utf-8")
        (root / "Notes").mkdir()
        (root / "Notes" / "keep.md").write_text("# Keep\nreal\n", encoding="utf-8")
        scanned = [
            p.relative_to(root).as_posix()
            for p in sorted(root.rglob("*.md"))
            if not is_hidden_or_excluded(p.relative_to(root), set())
        ]
        assert "Notes/keep.md" in scanned
        assert ".trash/deleted.md" not in scanned
        assert is_hidden_or_excluded(Path(".obsidian/app.md"), set())
        assert is_hidden_or_excluded(Path("Template/boilerplate.md"), {"Template"})
        assert not is_hidden_or_excluded(Path("Notes/note.md"), {"Template"})
        con.execute(
            """
            INSERT INTO chunks
              (id, path, heading, start_line, end_line, text,
               folder, filename, tags, modified_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "Algorithms.md:1",
                "Algorithms.md",
                "Search",
                1,
                2,
                "Binary search halves a sorted list.",
                "",
                "Algorithms.md",
                "[]",
                0,
            ),
        )
        assert rebuild_fts(con) == 1
        assert fts_query("what is binary search?") == '"binary" OR "search"'
        assert fts_search(con, "binary search", 1)[0]["path"] == "Algorithms.md"
        assert (
            merge_matches(
                [{"id": "a", "path": "A.md", "score": 0.0, "source": "vector"}],
                [{"id": "a", "path": "A.md", "score": 0.0, "source": "keyword"}],
                1,
            )[0]["source"]
            == "vector+keyword"
        )
        # P2-2: min-max normalizes the first-stage signal to [0, 1] so it blends
        # with lexical overlap instead of being ~60x smaller.
        assert minmax_norm([1.0, 3.0, 2.0]) == [0.0, 1.0, 0.5]
        assert minmax_norm([5.0, 5.0]) == [0.0, 0.0]
        # Word-boundary matching: "search" is a token in "vector search index" but
        # not in "deep research notes" (the old substring test matched both).
        assert "search" in set(keyword_terms("vector search index"))
        assert "search" not in set(keyword_terms("deep research notes"))
        # Lexical overlap still rescues a strong exact match from a middling
        # first-stage rank: the exact hit at rank 2 outranks the non-match at rank 1.
        rescued = rerank_matches(
            "binary search",
            [
                {"id": "top", "path": "A.md", "heading": "", "text": "graph traversal"},
                {"id": "hit", "path": "B.md", "heading": "", "text": "binary search halves a list"},
                {"id": "bot", "path": "C.md", "heading": "", "text": "hash tables"},
            ],
            1,
        )
        assert rescued[0]["id"] == "hit"
        docs = [
            {"path": "Search.md", "embedding": [1.0, 0.0]},
            {"path": "Graphs.md", "embedding": [0.0, 1.0]},
        ]
        assert rank_by_embedding([0.9, 0.1], docs, 1)[0]["path"] == "Search.md"
        history = [("what are my binary search notes?", "Binary search halves a sorted list.")]
        # P2-5: a pronoun follow-up folds in the prior question for retrieval.
        assert conversation_query(history, "what is its complexity?") == (
            "what are my binary search notes? what is its complexity?"
        )
        # A shared-term continuation also keeps the prior context.
        assert conversation_query(history, "show me more binary search variants") == (
            "what are my binary search notes? show me more binary search variants"
        )
        # A topic switch (no pronoun, no term overlap) retrieves on its own so
        # stale terms do not leak in.
        assert conversation_query(history, "how do I reload my zsh configuration?") == (
            "how do I reload my zsh configuration?"
        )
        assert conversation_query([], "first question") == "first question"
        messages = chat_messages(
            "what is its complexity?",
            [
                {
                    "path": "Algorithms.md",
                    "start_line": 1,
                    "end_line": 2,
                    "text": "Binary search is O(log n).",
                }
            ],
            history,
        )
        assert "Conversation so far" in messages[-1]["content"]
        assert "Current vault context" in messages[-1]["content"]
        assert "only the current vault context" in messages[0]["content"]
        source_text = sources_markdown(
            [{"path": "Algorithms.md", "heading": "Search", "start_line": 1, "end_line": 2}]
        )
        assert "[1] Algorithms.md:1-2 - Search" in source_text
        # P1-5: search/logs formatting helpers.
        assert snippet("a  b\n\nc") == "a b c"
        assert snippet("x" * 200, 10).endswith("…") and len(snippet("x" * 200, 10)) == 10
        rendered = format_search_results(
            [
                {
                    "path": "A.md",
                    "heading": "Search",
                    "start_line": 1,
                    "end_line": 2,
                    "score": 0.5,
                    "source": "vector+keyword",
                    "text": "Binary  search\nhalves a list.",
                }
            ]
        )
        assert "1\t0.500\tvector+keyword\tA.md:1-2  Search" in rendered
        assert "Binary search halves a list." in rendered
        assert format_search_results([]) == "No chunks matched."
        # OCR-4: image-aware citations. An OCR chunk cites the embed's line and the
        # image filename; a normal chunk keeps its line range. The filename heading
        # is suppressed everywhere (it would just repeat the "(image: ...)" tag).
        img_match = {
            "path": "engine-maintenance.md",
            "heading": "image-66.png",
            "start_line": 120,
            "end_line": 120,
            "image_path": "Attachments/image-66.png",
            "text": "banjo bolt torque 437 in-lb",
            "score": 0.9,
            "source": "vector",
        }
        cite = "engine-maintenance.md:120 (image: image-66.png)"
        assert format_citation(img_match) == cite
        assert format_citation({"path": "A.md", "start_line": 1, "end_line": 2}) == "A.md:1-2"
        assert cite in format_search_results([img_match])
        assert " - image-66.png" not in format_search_results([img_match])
        assert cite in sources_markdown([img_match])
        assert cite in format_context([img_match])
        assert cite in format_mcp_matches([img_match])
        # PDF-4: pdf-page citations. image_path's #page=N anchor renders as
        # `(pdf: file.pdf p.N)` on every surface, with the heading (which would
        # just repeat it) suppressed like the image branch.
        pdf_match = {
            "path": "Reading.md",
            "heading": "manual.pdf p.12",
            "start_line": 3,
            "end_line": 3,
            "image_path": "Attachments/manual.pdf#page=12",
            "text": "torque the banjo bolt to 437 in-lb",
            "score": 0.8,
            "source": "keyword",
        }
        pdf_cite = "Reading.md:3 (pdf: manual.pdf p.12)"
        assert format_citation(pdf_match) == pdf_cite
        assert pdf_cite in format_search_results([pdf_match])
        assert " - manual.pdf p.12" not in format_search_results([pdf_match])
        assert pdf_cite in sources_markdown([pdf_match])
        assert pdf_cite in format_context([pdf_match])
        assert pdf_cite in format_mcp_matches([pdf_match])
        pdf_qid = log_query(
            con,
            "banjo torque?",
            1,
            1,
            "keyword",
            [{**pdf_match, "id": "pdf1", "distance": 0.3}],
            "437 in-lb.",
            0.01,
        )
        assert pdf_cite in format_query_detail(*query_detail(db, pdf_qid))
        # It round-trips through the query log into `logs --id N`.
        img_qid = log_query(
            con,
            "banjo bolt torque?",
            1,
            1,
            "vector",
            [{**img_match, "id": "img1", "distance": 0.2}],
            "437 in-lb.",
            0.01,
        )
        assert cite in format_query_detail(*query_detail(db, img_qid))
        assert extract_tags("# Search\nUse #algorithm and #cs/search") == [
            "algorithm",
            "cs/search",
        ]
        # Tags inside code fences are not Obsidian tags (P0-1).
        assert extract_tags("```c\n#include <stdio.h>\n#define X 1\n```\nSee #realtag here.") == [
            "realtag"
        ]
        assert metadata_matches(
            {"path": "Recipes/shell-recipes.md", "folder": "Recipes", "tags": ["shell"]},
            {"path": "Recipes/%", "folder": "Recipes", "tags": ["shell"]},
        )
        assert not metadata_matches(
            {"path": "Recipes/shell-recipes.md", "folder": "Recipes", "tags": ["shell"]},
            {"tags": ["python"]},
        )
        # P2-6: --since parsing and the modified_at filter.
        assert parse_since("2026-01-01") == int(
            datetime.datetime.strptime("2026-01-01", "%Y-%m-%d").timestamp()
        )
        assert parse_since("7d") <= int(time.time()) - 7 * 86400 + 2
        assert parse_since("2w") <= int(time.time()) - 14 * 86400 + 2
        cutoff = parse_since("2026-01-01")
        assert metadata_matches(
            {"path": "a.md", "folder": "", "tags": [], "modified_at": cutoff + 10},
            {"since": cutoff},
        )
        assert not metadata_matches(
            {"path": "a.md", "folder": "", "tags": [], "modified_at": cutoff - 10},
            {"since": cutoff},
        )
        # Recency is a tiny additive tiebreak: with equal relevance the newer
        # chunk scores exactly RERANK_RECENCY_WEIGHT higher, not enough to override
        # a real first-stage or overlap gap.
        recency = rerank_matches(
            "graph search",
            [
                {
                    "id": "old",
                    "path": "A.md",
                    "heading": "",
                    "text": "graph search",
                    "modified_at": 1000,
                },
                {
                    "id": "new",
                    "path": "A.md",
                    "heading": "",
                    "text": "graph search",
                    "modified_at": 2000,
                },
            ],
            2,
        )
        scored = {m["id"]: m["score"] for m in recency}
        # old is rank 1 (fs_norm 1.0, recency_norm 0.0); new is rank 2 (fs 0.0, recency 1.0).
        assert abs(scored["old"] - (RERANK_FS_WEIGHT + 1.0)) < 1e-9
        assert abs(scored["new"] - (1.0 + RERANK_RECENCY_WEIGHT)) < 1e-9
        # P2-4: wikilink extraction, resolution, and neighbor boost.
        assert extract_wikilinks(
            "See [[Graphs]] and [[Trees|tree notes]] and [[CodingProblems#Heading]]."
        ) == ["CodingProblems", "Graphs", "Trees"]
        # Comma-bearing array literals are dropped; fenced code is stripped first.
        assert extract_wikilinks("[[Graphs]] and [[1, 2]] and [[r0, c0]]") == ["Graphs"]
        assert extract_wikilinks("```\n[[1,3]]\n```\n[[Trees]]") == ["Trees"]
        # OCR-1: embedded-image extraction — Markdown ![alt](path) and Obsidian
        # ![[image]] embeds, with line numbers, raster-only, fence-aware, skipping
        # remote URLs and non-raster formats. A leading ./ and %20 are normalized.
        img_doc = (
            "# Notes\n"  # 1
            "![437](./Attachments/image-66.png)\n"  # 2
            "prose\n"  # 3
            "![[diagram.jpg|200]]\n"  # 4
            "![remote](https://example.com/x.png)\n"  # 5
            "![doc](report.pdf)\n"  # 6
            "```\n"  # 7
            "![fenced](in-code.png)\n"  # 8
            "```\n"  # 9
            "![w](<Attachments/a%20b.png>)\n"  # 10
            "![[photo.WEBP]]\n"  # 11
        )
        assert extract_image_refs(img_doc) == [
            ("Attachments/image-66.png", 2),
            ("diagram.jpg", 4),
            ("Attachments/a b.png", 10),
            ("photo.WEBP", 11),
        ]
        # A note with no embeds yields nothing; a bare link (no leading !) is not one.
        assert extract_image_refs("[not an embed](image.png)\nplain text") == []
        # PDF-1: referenced-PDF extraction. Unlike images, plain links count too
        # (linking is the common Obsidian idiom for PDFs); #page anchors are
        # stripped; fenced code, remote URLs, and non-PDF targets are skipped.
        pdf_doc = (
            "# Docs\n"  # 1
            "![[manual.pdf]]\n"  # 2
            "see [[Attachments/spec.pdf#page=12]] too\n"  # 3
            "[the report](./reports/q3%20report.pdf)\n"  # 4
            "![embedded](scan.pdf#page=2)\n"  # 5
            "[remote](https://example.com/x.pdf)\n"  # 6
            "[[NotAPdf]] and ![img](image-66.png)\n"  # 7
            "```\n"  # 8
            "[[fenced.pdf]]\n"  # 9
            "```\n"  # 10
        )
        assert extract_pdf_refs(pdf_doc) == [
            ("manual.pdf", 2),
            ("Attachments/spec.pdf", 3),
            ("reports/q3 report.pdf", 4),
            ("scan.pdf", 5),
        ]
        # The same doc through the image extractor still sees only the image, and
        # the pdf extractor never picks up image embeds.
        assert extract_image_refs(pdf_doc) == [("image-66.png", 7)]
        assert extract_pdf_refs("plain text, no refs") == []
        # OCR-2: engine selection is pure and injectable. `auto` prefers Apple
        # Vision on macOS, falls back to tesseract, and errors when neither exists;
        # an explicit engine wins; an unknown engine name is rejected.
        yes_module, no_module = (lambda _n: True), (lambda _n: False)
        yes_bin, no_bin = (lambda _n: "/usr/bin/tesseract"), (lambda _n: None)
        assert (
            resolve_engine({}, "darwin", yes_module, no_bin) == "apple"
        )  # Apple available -> Apple
        assert (
            resolve_engine({}, "darwin", no_module, yes_bin) == "tesseract"
        )  # no Apple -> tesseract
        assert (
            resolve_engine({}, "linux", no_module, yes_bin) == "tesseract"
        )  # non-macOS never picks Apple
        assert (
            resolve_engine({"RAG_OCR_ENGINE": "apple"}, "linux", no_module, no_bin) == "apple"
        )  # explicit engine wins over availability
        try:
            resolve_engine({}, "linux", no_module, no_bin)
            assert False, "expected SystemExit when no engine is available"
        except SystemExit:
            pass
        try:
            resolve_engine({"RAG_OCR_ENGINE": "bogus"}, "darwin", yes_module, yes_bin)
            assert False, "expected SystemExit on unknown engine name"
        except SystemExit:
            pass
        # RAG_OCR toggle: unset/0/false/off are off; 1/true/yes/on are on.
        assert ocr_enabled({"RAG_OCR": "1"}) and ocr_enabled({"RAG_OCR": "true"})
        assert ocr_enabled({"RAG_OCR": "yes"}) and ocr_enabled({"RAG_OCR": "on"})
        assert not ocr_enabled({}) and not ocr_enabled({"RAG_OCR": "0"})
        assert not ocr_enabled({"RAG_OCR": "off"}) and not ocr_enabled({"RAG_OCR": "  "})
        # normalize_ocr_text trims edges and collapses blank-line runs; a blank
        # image yields "" so the indexer skips it (O3: do nothing for non-text).
        assert normalize_ocr_text("  \n\nfoo\n\n\nbar  \n\n") == "foo\n\nbar"
        assert normalize_ocr_text("   \n\t\n") == ""
        # make_ocr_fn binds a real engine name to a normalizing callable; swap in a
        # stub engine so the plumbing is exercised without a native OCR backend.
        ENGINES["stub"] = lambda path: f"  text of {path.name}\n\n\n"
        try:
            fn = make_ocr_fn("stub")
            assert fn(Path("Attachments/x.png")) == "text of x.png"
        finally:
            del ENGINES["stub"]
        # PDF-2: text-first page extraction with scanned-page OCR fallback, offline
        # (injected extractors, no poppler). Page 1 has embedded text and is kept
        # as-is; page 2 is scanned (no text -> render+OCR); page 3 is blank either
        # way and is dropped.
        assert pdf_enabled({"RAG_OCR_PDF": "1"}) and pdf_enabled({"RAG_OCR_PDF": "yes"})
        assert not pdf_enabled({}) and not pdf_enabled({"RAG_OCR_PDF": "off"})
        assert pdf_max_pages({}) == 100
        assert pdf_max_pages({"RAG_OCR_PDF_MAX_PAGES": "5"}) == 5
        rendered = []

        def fake_render(_path, page, out_dir):
            rendered.append(page)
            return out_dir / f"page-{page}.png"

        embedded_page = "This page has plenty of embedded text to keep as-is."
        fake_texts = lambda _p: [embedded_page, "", "  \n "]
        pdf_ocr = lambda p: "OCR of a scanned page with enough text" if "page-2" in p.name else ""
        pages = pdf_pages(
            Path("Attachments/manual.pdf"), pdf_ocr, page_texts=fake_texts, render_page=fake_render
        )
        assert pages == [(1, embedded_page), (2, "OCR of a scanned page with enough text")]
        assert rendered == [2, 3]  # page 1 had text; only low-text pages hit OCR
        # The page cap truncates with a stderr note instead of processing a book.
        capped = pdf_pages(
            Path("book.pdf"), pdf_ocr, max_pages=1,
            page_texts=lambda _p: [embedded_page, embedded_page],
        )
        assert capped == [(1, embedded_page)]
        # A broken/encrypted PDF is skipped (empty result), not fatal to the run.
        def locked(_p):
            raise PdfError("Incorrect password")

        assert pdf_pages(Path("locked.pdf"), pdf_ocr, page_texts=locked) == []
        # OCR-3: incremental image OCR plumbing, end to end but offline (stub
        # engine, no relay). A mini-vault with a note embedding two images.
        ivault = root / "ivault"
        (ivault / "Attachments").mkdir(parents=True)
        img_a = ivault / "Attachments" / "a.png"
        img_b = ivault / "Attachments" / "b.png"
        img_a.write_bytes(b"AAAA-v1")
        img_b.write_bytes(b"BBBB-v1")
        inote = ivault / "Trip.md"
        inote.write_text(
            "# Trip\n![diagram](Attachments/a.png)\ntext\n![[b.png]]\n", encoding="utf-8"
        )
        # Resolution: a path ref relative to the note/vault, and a bare Obsidian name.
        iindex = build_attachment_index(ivault, set(), IMAGE_EXTS)
        assert iindex["a.png"] == "Attachments/a.png"
        assert resolve_attachment_ref("Attachments/a.png", "Trip.md", ivault, iindex) == "Attachments/a.png"
        assert resolve_attachment_ref("b.png", "Trip.md", ivault, iindex) == "Attachments/b.png"
        assert resolve_attachment_ref("../../etc/passwd.png", "Trip.md", ivault, iindex) is None
        assert resolve_attachment_ref("nope.png", "Trip.md", ivault, iindex) is None
        itext = inote.read_text(encoding="utf-8")
        current = resolve_note_images(ivault, "Trip.md", itext, iindex)
        assert list(current) == ["Attachments/a.png", "Attachments/b.png"]
        assert current["Attachments/a.png"][0] == 2  # embed line of a.png
        assert current["Attachments/b.png"][0] == 4  # embed line of b.png
        # A counting stub proves OCR runs once per new/changed image, not per run.
        ocr_calls = []

        def counting_ocr(path):
            ocr_calls.append(path.name)
            return f"OCR<{path.name}>"

        icon = connect(root / "ocr.sqlite3")
        imeta = chunk_metadata("Trip.md", itext, 0)

        def sync(images, ocr, cache):
            # index() clears the note's chunks before rebuilding; mirror that here.
            icon.execute("DELETE FROM chunks WHERE path = ?", ("Trip.md",))
            sync_note_images(icon, ivault, "Trip.md", images, ocr, cache, imeta, [], {}, set())

        # First index of the note's images: both are new, so both are OCR'd.
        assert note_images_dirty(icon, "Trip.md", current)
        sync(current, counting_ocr, {})
        assert sorted(ocr_calls) == ["a.png", "b.png"]
        img_rows = icon.execute(
            "SELECT heading, text, image_path, start_line, end_line FROM chunks "
            "WHERE path = ? AND image_path IS NOT NULL ORDER BY image_path",
            ("Trip.md",),
        ).fetchall()
        assert img_rows == [
            ("a.png", "OCR<a.png>", "Attachments/a.png", 2, 2),
            ("b.png", "OCR<b.png>", "Attachments/b.png", 4, 4),
        ]
        # Recorded now, so an unchanged image set is not dirty (no reprocessing).
        current_again = resolve_note_images(ivault, "Trip.md", itext, iindex)
        assert not note_images_dirty(icon, "Trip.md", current_again)
        # Change only a.png's bytes: the set is dirty, and re-sync OCRs a.png only —
        # b.png reuses its cached text (incremental OCR, the core guarantee).
        img_a.write_bytes(b"AAAA-v2-different")
        current_v2 = resolve_note_images(ivault, "Trip.md", itext, iindex)
        assert note_images_dirty(icon, "Trip.md", current_v2)
        ocr_calls.clear()
        sync(current_v2, counting_ocr, {})
        assert ocr_calls == ["a.png"]
        # A non-text image (empty OCR) is recorded so it is not re-OCR'd, but yields
        # no chunk (O3: do nothing for non-text images).
        (ivault / "Attachments" / "c.png").write_bytes(b"CCCC")
        inote.write_text(
            "# Trip\n![[b.png]]\n![blank](Attachments/c.png)\n", encoding="utf-8"
        )
        itext2 = inote.read_text(encoding="utf-8")
        current_v3 = resolve_note_images(ivault, "Trip.md", itext2, iindex)
        blank_ocr = lambda path: "" if path.name == "c.png" else f"OCR<{path.name}>"
        sync(current_v3, blank_ocr, {})
        # c.png is recorded in images but has no chunk; a.png (dropped from the note)
        # is gone from images entirely.
        recorded_paths = {
            r[0] for r in icon.execute("SELECT path FROM images WHERE note_path = ?", ("Trip.md",))
        }
        assert recorded_paths == {"Attachments/b.png", "Attachments/c.png"}
        assert not icon.execute(
            "SELECT 1 FROM chunks WHERE path = ? AND image_path = ?",
            ("Trip.md", "Attachments/c.png"),
        ).fetchone()
        assert icon.execute(
            "SELECT 1 FROM chunks WHERE path = ? AND image_path = ?",
            ("Trip.md", "Attachments/b.png"),
        ).fetchone()
        # PDF-3: incremental PDF plumbing, end to end but offline (stub pdf_fn, no
        # poppler). A note linking one PDF; pages become chunks with a "file.pdf
        # p.N" heading and a #page=N anchor in image_path.
        pdf_file = ivault / "Attachments" / "manual.pdf"
        pdf_file.write_bytes(b"%PDF-v1")
        pnote = ivault / "Reading.md"
        pnote.write_text("# Reading\nintro\n[[manual.pdf]]\n", encoding="utf-8")
        pindex = build_attachment_index(ivault, set(), IMAGE_EXTS + PDF_EXTS)
        assert pindex["manual.pdf"] == "Attachments/manual.pdf"
        ptext = pnote.read_text(encoding="utf-8")
        pcur = resolve_note_pdfs(ivault, "Reading.md", ptext, pindex)
        assert list(pcur) == ["Attachments/manual.pdf"]
        assert pcur["Attachments/manual.pdf"][0] == 3  # the link's line in the note
        # A counting stub proves extraction runs once per new/changed PDF.
        pdf_calls = []

        def counting_pdf(path):
            pdf_calls.append(path.name)
            return [(1, f"PAGE1<{path.name}>"), (2, f"PAGE2<{path.name}>")]

        pmeta = chunk_metadata("Reading.md", ptext, 0)

        def psync(pdfs, fn, cache):
            icon.execute("DELETE FROM chunks WHERE path = ?", ("Reading.md",))
            sync_note_pdfs(icon, ivault, "Reading.md", pdfs, fn, cache, pmeta, [], {}, set())

        assert note_pdfs_dirty(icon, "Reading.md", pcur)
        psync(pcur, counting_pdf, {})
        assert pdf_calls == ["manual.pdf"]
        pdf_rows = icon.execute(
            "SELECT heading, text, image_path, start_line, end_line FROM chunks "
            "WHERE path = ? ORDER BY heading",
            ("Reading.md",),
        ).fetchall()
        assert pdf_rows == [
            ("manual.pdf p.1", "PAGE1<manual.pdf>", "Attachments/manual.pdf#page=1", 3, 3),
            ("manual.pdf p.2", "PAGE2<manual.pdf>", "Attachments/manual.pdf#page=2", 3, 3),
        ]
        # Unchanged bytes: not dirty, and a re-sync reuses the cached page text.
        assert not note_pdfs_dirty(
            icon, "Reading.md", resolve_note_pdfs(ivault, "Reading.md", ptext, pindex)
        )
        pdf_calls.clear()
        psync(resolve_note_pdfs(ivault, "Reading.md", ptext, pindex), counting_pdf, {})
        assert pdf_calls == []
        assert icon.execute(
            "SELECT COUNT(*) FROM chunks WHERE path = ?", ("Reading.md",)
        ).fetchone()[0] == 2
        # Changed bytes force re-extraction, exactly like a changed image.
        pdf_file.write_bytes(b"%PDF-v2-different")
        pcur_v2 = resolve_note_pdfs(ivault, "Reading.md", ptext, pindex)
        assert note_pdfs_dirty(icon, "Reading.md", pcur_v2)
        psync(pcur_v2, counting_pdf, {})
        assert pdf_calls == ["manual.pdf"]
        con.execute(
            """
            INSERT INTO chunks
              (id, path, heading, start_line, end_line, text,
               folder, filename, tags, modified_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "Graphs.md:1",
                "Graphs.md",
                "Graphs",
                1,
                2,
                "BFS uses a queue.",
                "",
                "Graphs.md",
                "[]",
                0,
            ),
        )
        con.execute(
            "INSERT INTO links (src_path, target) VALUES (?, ?)", ("Algorithms.md", "Graphs")
        )
        con.execute(
            "INSERT INTO links (src_path, target) VALUES (?, ?)", ("Algorithms.md", "Algorithms")
        )
        # 'Graphs' resolves to Graphs.md; the 'Algorithms' self-link is excluded.
        assert resolve_links(con, ["Algorithms.md"]) == {"Graphs.md"}
        boosted = apply_link_boost(
            con,
            [
                {"path": "Algorithms.md", "source": "vector"},
                {"path": "Graphs.md", "source": "keyword"},
            ],
            seed=1,
        )
        assert "link" in boosted[1]["source"] and "link" not in boosted[0]["source"]
        # The reranker turns the link tag into a bounded score bump.
        assert LINK_BOOST > 0
        # P1-1a: --path is case-insensitive, like SQL LIKE, so a lowercase pattern
        # still matches a capitalized note name.
        assert like("algorithms.md", "algorithm%")
        assert like("Recipes/shell-recipes.md", "recipes/%")
        assert not like("algorithms.md", "graph%")
        # P1-1b: repeated --tag values are OR'd — a chunk with any wanted tag matches.
        assert metadata_matches(
            {"path": "x.md", "folder": "", "tags": ["shell"]},
            {"tags": ["python", "shell"]},
        )
        # P1-1c: an empty index and filters-matched-nothing are distinct messages.
        empty_db = connect(root / "empty.sqlite3")
        assert "index" in no_match_message(empty_db, None)
        assert "filters" in no_match_message(con, {"path": "Zzz%"})
        assert "question" in no_match_message(con, None)
        qid = log_query(
            con,
            "binary search?",
            1,
            1,
            "vector",
            [
                {
                    "id": "Algorithms.md:1",
                    "path": "Algorithms.md",
                    "heading": "Search",
                    "start_line": 1,
                    "end_line": 2,
                    "distance": 0.1,
                }
            ],
            "Binary search halves a sorted list.",
            0.01,
            "expanded binary search?",
        )
        assert (
            con.execute("SELECT COUNT(*) FROM query_matches WHERE query_id = ?", (qid,)).fetchone()[
                0
            ]
            == 1
        )
        logged = con.execute(
            "SELECT retrieval_question FROM queries WHERE id = ?", (qid,)
        ).fetchone()[0]
        assert logged == "expanded binary search?"
        # P1-5: `logs --id N` renders one stored query and its matches.
        detail = query_detail(db, qid)
        assert detail is not None
        detail_text = format_query_detail(*detail)
        assert f"query {qid}" in detail_text
        assert "question:  binary search?" in detail_text
        assert "retrieval: expanded binary search?" in detail_text
        assert "Algorithms.md:1-2" in detail_text
        assert "Binary search halves a sorted list." in detail_text
        assert query_detail(db, 999999) is None
        assert eval_hit(
            {"expected_paths": ["Algorithms.md"]}, [{"path": "Algorithms.md", "id": "x"}]
        )
        assert not eval_hit(
            {"expected_paths": ["Graphs.md"]}, [{"path": "Algorithms.md", "id": "x"}]
        )
        # P2-1: first-hit rank and hit-rate@k / MRR metrics.
        assert (
            first_hit_rank(
                {"expected_paths": ["A.md"]},
                [{"path": "B.md", "id": "x"}, {"path": "A.md", "id": "y"}],
            )
            == 2
        )
        assert first_hit_rank({"expected_paths": ["Z.md"]}, [{"path": "A.md", "id": "x"}]) == 0
        assert (
            first_hit_rank(
                {"expected_paths": [], "expected_chunk_ids": ["c1"]},
                [{"path": "A.md", "id": "c1"}],
            )
            == 1
        )
        metrics = eval_metrics([1, 2, 0, 0])
        assert metrics["n"] == 4 and metrics["hits"] == 2
        assert abs(metrics["hit_rate"] - 0.5) < 1e-9
        assert abs(metrics["mrr"] - (1 + 0.5) / 4) < 1e-9
        assert eval_metrics([])["mrr"] == 0.0 and eval_metrics([])["hit_rate"] == 0.0
        # P1-4: transient relay errors retry with backoff, then succeed. Sleep is
        # stubbed so the test does not actually wait.
        no_sleep = lambda _s: None
        calls = []

        def flaky():
            calls.append(1)
            if len(calls) < 3:
                raise urllib.error.HTTPError("u", 503, "overloaded", {}, None)
            return {"ok": True}

        assert with_retries(flaky, backoff=(0, 0), sleep=no_sleep) == {"ok": True}
        assert len(calls) == 3
        # A non-retryable status (400) fails immediately without retrying.
        tries = []

        def bad_request():
            tries.append(1)
            raise urllib.error.HTTPError("u", 400, "bad", {}, None)

        try:
            with_retries(bad_request, backoff=(0, 0), sleep=no_sleep)
            assert False, "expected HTTPError to propagate"
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        assert len(tries) == 1
        # A retryable status that never recovers re-raises the last error.
        persistent = []

        def always_503():
            persistent.append(1)
            raise urllib.error.HTTPError("u", 503, "overloaded", {}, None)

        try:
            with_retries(always_503, backoff=(0, 0), sleep=no_sleep)
            assert False, "expected HTTPError after exhausting retries"
        except urllib.error.HTTPError as exc:
            assert exc.code == 503
        assert len(persistent) == 3
        assert is_retryable_error(TimeoutError())
        assert is_retryable_error(urllib.error.URLError(TimeoutError()))
        assert is_retryable_error(urllib.error.HTTPError("u", 429, "slow", {}, None))
        assert not is_retryable_error(urllib.error.HTTPError("u", 404, "gone", {}, None))
        assert not is_retryable_error(urllib.error.URLError(ssl.SSLCertVerificationError()))
        # P3-2: SSE delta parsing and the RAG_STREAM toggle.
        assert sse_content('data: {"choices":[{"delta":{"content":"Hel"}}]}') == "Hel"
        assert sse_content('data: {"choices":[{"delta":{"content":"lo"}}]}') == "lo"
        assert sse_content("data: [DONE]") is None
        assert sse_content(": keepalive comment") is None
        assert sse_content('data: {"choices":[{"delta":{"role":"assistant"}}]}') is None
        assert sse_content("data: not json") is None
        # Reassembling deltas reconstructs the full message.
        events = [
            'data: {"choices":[{"delta":{"content":"Bin"}}]}',
            'data: {"choices":[{"delta":{"content":"ary"}}]}',
            "data: [DONE]",
        ]
        assert "".join(d for d in map(sse_content, events) if d) == "Binary"
        assert _truthy("1") and _truthy("true") and _truthy("yes") and _truthy("on")
        assert not _truthy("0") and not _truthy("false") and not _truthy("") and not _truthy("off")
        # Endpoint resolution: service-specific var wins, shared var is the fallback,
        # trailing slash trimmed, and missing config raises a clear error.
        embed_vars = (
            ("RAG_EMBED_BASE_URL",) + SHARED_URL_VARS,
            ("RAG_EMBED_API_KEY",) + SHARED_KEY_VARS,
        )
        assert resolve_endpoint(
            {"RAG_EMBED_BASE_URL": "https://embed/", "RAG_API_KEY": "k"}, *embed_vars, "embedding"
        ) == ("https://embed", "k")
        chat_vars = (
            ("RAG_CHAT_BASE_URL",) + SHARED_URL_VARS,
            ("RAG_CHAT_API_KEY",) + SHARED_KEY_VARS,
        )
        assert resolve_endpoint(
            {"RAG_BASE_URL": "https://relay", "RAG_API_KEY": "sk"}, *chat_vars, "chat"
        ) == ("https://relay", "sk")
        try:
            resolve_endpoint({}, *embed_vars, "embedding")
            assert False, "expected SystemExit on missing config"
        except SystemExit:
            pass
        # P3-3: MCP JSON-RPC dispatch (pure; no stdio, no relay).
        init = mcp_handle(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-06-18"},
            },
            con,
            root,
        )
        assert init["result"]["protocolVersion"] == "2025-06-18"
        assert "tools" in init["result"]["capabilities"]
        assert init["result"]["serverInfo"]["name"] == "vault-rag"
        # An older client version is echoed back (honored) per the spec.
        assert (
            mcp_handle(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": "2024-11-05"},
                },
                con,
                root,
            )["result"]["protocolVersion"]
            == "2024-11-05"
        )
        # Notifications get no reply.
        assert (
            mcp_handle({"jsonrpc": "2.0", "method": "notifications/initialized"}, con, root) is None
        )
        # tools/list advertises both tools with object input schemas.
        listed = mcp_handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, con, root)
        assert {t["name"] for t in listed["result"]["tools"]} == {"search", "get_note"}
        assert all(t["inputSchema"]["type"] == "object" for t in listed["result"]["tools"])
        # ping -> {}, unknown method -> -32601, unknown tool -> -32602.
        assert mcp_handle({"jsonrpc": "2.0", "id": 3, "method": "ping"}, con, root)["result"] == {}
        assert (
            mcp_handle({"jsonrpc": "2.0", "id": 4, "method": "nope"}, con, root)["error"]["code"]
            == -32601
        )
        assert (
            mcp_handle(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {"name": "bogus", "arguments": {}},
                },
                con,
                root,
            )["error"]["code"]
            == -32602
        )
        # get_note reads only indexed paths: a traversal path is rejected as isError.
        assert (
            mcp_handle(
                {
                    "jsonrpc": "2.0",
                    "id": 6,
                    "method": "tools/call",
                    "params": {"name": "get_note", "arguments": {"path": "../secret.md"}},
                },
                con,
                root,
            )["result"]["isError"]
            is True
        )
        # get_note returns the requested line range of an indexed note.
        (root / "McpNote.md").write_text("line one\nline two\nline three\n", encoding="utf-8")
        con.execute("INSERT INTO files (path, hash) VALUES (?, ?)", ("McpNote.md", "h"))
        note_result = mcp_handle(
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "get_note",
                    "arguments": {"path": "McpNote.md", "start_line": 2, "end_line": 3},
                },
            },
            con,
            root,
        )["result"]
        assert note_result["isError"] is False
        assert "line two" in note_result["content"][0]["text"]
        assert "line one" not in note_result["content"][0]["text"]
        # Scheduled-index helpers (pure; no launchctl/filesystem side effects).
        assert parse_hhmm("23:00") == (23, 0)
        assert parse_hhmm("9:30") == (9, 30)
        for bad in ("24:00", "12:60", "nope", "1200"):
            try:
                parse_hhmm(bad)
                assert False, f"expected SystemExit for {bad!r}"
            except SystemExit:
                pass
        plist = launchd_plist(Path("/x/daily-index.sh"), 23, 0)
        assert "com.vault-rag.daily-index" in plist
        assert "<integer>23</integer>" in plist and "/x/daily-index.sh" in plist
        assert cron_line(Path("/x/daily-index.sh"), 7, 5) == "5 7 * * * /x/daily-index.sh"
