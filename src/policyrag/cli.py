from __future__ import annotations

import argparse
import sys

from .answerer import ClaudeAnswerer, ExtractiveAnswerer
from .chunker import load_directory
from .evaluate import evaluate, load_questions
from .retriever import BM25Retriever


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="policyrag", description="Ask questions over policy documents (RAG)")
    p.add_argument("--docs", default="sample_docs", help="folder of .md/.txt documents")
    p.add_argument("-k", type=int, default=3, help="chunks to retrieve")
    sub = p.add_subparsers(dest="cmd", required=True)
    ask = sub.add_parser("ask", help="answer one question")
    ask.add_argument("question")
    ask.add_argument("--llm", action="store_true", help="use Claude (needs ANTHROPIC_API_KEY) instead of extractive")
    ev = sub.add_parser("eval", help="measure retrieval quality")
    ev.add_argument("--questions", default="eval/questions.jsonl")
    ev.add_argument("--min-hit", type=float, default=0.8, help="exit 1 if hit@k falls below this (CI gate)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        retriever = BM25Retriever(load_directory(args.docs))
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.cmd == "eval":
        try:
            res = evaluate(retriever, load_questions(args.questions), k=args.k)
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"questions={res.n}  hit@{res.k}={res.hit_at_k:.2f}  MRR={res.mrr:.2f}")
        for m in res.misses:
            print(f"  MISS: {m}")
        return 0 if res.hit_at_k >= args.min_hit else 1

    try:
        answerer = ClaudeAnswerer() if args.llm else ExtractiveAnswerer()
        ans = answerer.answer(args.question, retriever.search(args.question, k=args.k))
    except Exception as exc:  # network/auth/missing-package errors from the LLM path
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(ans.text)
    for i, h in enumerate(ans.sources, 1):
        print(f"  [{i}] {h.chunk.source} - {h.chunk.heading} (score {h.score:.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
