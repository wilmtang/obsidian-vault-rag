# Copyright (C) 2026 wilmtang <wilm.tang@outlook.com>
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Retrieval eval set and hit-rate@k / MRR metrics."""

import json
from pathlib import Path

from vault_rag.config import DEFAULT_CANDIDATES
from vault_rag.retrieval import search


def load_eval_cases(path: Path) -> list[dict]:
    cases = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        case = json.loads(line)
        if not case.get("question") or not case.get("expected_paths"):
            raise SystemExit(f"{path}:{line_no} needs question and expected_paths")
        cases.append(case)
    return cases


def first_hit_rank(case: dict, matches: list[dict]) -> int:
    """1-based rank of the first match whose path or chunk id is expected, else 0.
    Rank drives both hit-rate@k (rank > 0) and MRR (1/rank)."""
    expected_paths = set(case["expected_paths"])
    expected_chunks = set(case.get("expected_chunk_ids", []))
    for rank, match in enumerate(matches, 1):
        if match["path"] in expected_paths or match["id"] in expected_chunks:
            return rank
    return 0


def eval_hit(case: dict, matches: list[dict]) -> bool:
    return first_hit_rank(case, matches) > 0


def eval_metrics(ranks: list[int]) -> dict:
    """hit-rate@k and mean reciprocal rank from per-case first-hit ranks (0 = miss).

    Binary any-hit cannot tell whether a chunking or reranker change helped or
    only reshuffled the winners; MRR rewards ranking the right note higher, so
    P2 changes can be compared instead of guessed at."""
    n = len(ranks)
    hits = sum(1 for r in ranks if r)
    mrr = sum(1 / r for r in ranks if r) / n if n else 0.0
    return {"n": n, "hits": hits, "hit_rate": hits / n if n else 0.0, "mrr": mrr}


def run_eval(
    db: Path,
    path: Path,
    limit: int,
    mode: str = "hybrid",
    candidates: int = DEFAULT_CANDIDATES,
    compare: bool = False,
) -> dict:
    """Score the eval set and print hit-rate@k and MRR. ``compare`` runs all three
    retrieval modes in one pass so their metrics sit side by side."""
    cases = load_eval_cases(path)
    modes = ["hybrid", "vector", "keyword"] if compare else [mode]
    summary = {}
    for m in modes:
        ranks = []
        for case in cases:
            matches = search(db, case["question"], limit, mode=m, candidates=candidates)
            rank = first_hit_rank(case, matches)
            ranks.append(rank)
            if not compare:
                status = "PASS" if rank else "FAIL"
                pos = f"@{rank}" if rank else "-"
                got = ", ".join(match["path"] for match in matches[:3])
                print(f"{status}\t{pos:>3}\t{case['question']}\tgot: {got}")
        summary[m] = eval_metrics(ranks)
    print()
    print(f"metrics @k={limit}, candidates={candidates}  (n={len(cases)} cases)")
    print(f"{'mode':<8}{'hit-rate':>10}{'MRR':>8}")
    for m in modes:
        s = summary[m]
        print(f"{m:<8}{s['hit_rate'] * 100:>9.1f}%{s['mrr']:>8.3f}")
    return summary
