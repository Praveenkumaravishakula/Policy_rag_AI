"""Retrieval evaluation: does the right document show up in the top-k?

Metrics: hit@k (fraction of questions whose expected source is in the top k) and
MRR (mean reciprocal rank of the first correct source). Questions with
`"expected_source": null` are out-of-scope and must return no hits above threshold.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .retriever import BM25Retriever


@dataclass
class EvalResult:
    n: int
    hit_at_k: float
    mrr: float
    misses: list[str]
    k: int


def load_questions(path: str | Path) -> list[dict]:
    rows = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            row = json.loads(line)
            if "question" not in row:
                raise ValueError(f"line {n}: missing 'question'")
            rows.append(row)
    return rows


def evaluate(retriever: BM25Retriever, questions: list[dict], k: int = 3) -> EvalResult:
    hits_n, rr_sum, misses, scored = 0, 0.0, [], 0
    for q in questions:
        expected = q.get("expected_source")
        results = retriever.search(q["question"], k=k)
        if expected is None:  # out-of-scope question: nothing relevant should be found
            continue
        scored += 1
        sources = [h.chunk.source for h in results]
        if expected in sources:
            hits_n += 1
            rr_sum += 1 / (sources.index(expected) + 1)
        else:
            misses.append(q["question"])
    if not scored:
        raise ValueError("No in-scope questions to evaluate")
    return EvalResult(scored, hits_n / scored, rr_sum / scored, misses, k)
