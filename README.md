# policy-rag

Retrieval-augmented question answering over policy documents, plus an evaluation harness.
Built to show the full RAG loop end to end: **chunk, retrieve, ground, cite, evaluate**.

- Retriever: BM25 implemented from scratch (no vector DB), heading-aware chunking
- Generation: offline extractive answerer, or grounded Claude answers with `[n]` citations
- Refuses when the sources do not contain the answer (no hallucinated answers)
- Eval: hit@k and MRR on a labelled question set, including out-of-scope questions

## Run
```
pip install -e ".[dev]"            # add ".[llm]" for Claude
policyrag ask "How many days of annual leave do I get?"
policyrag eval
set ANTHROPIC_API_KEY=...           (export on macOS/Linux)
policyrag ask --llm "Can I share a Confidential file with a vendor?"
pytest
```
Put your own `.md`/`.txt` files in a folder and pass `--docs yourfolder`.

## Design notes (good interview talking points)
- **Why BM25 first:** strong lexical baseline, zero infrastructure, and the eval harness tells you
  whether embeddings are even needed. Next step is a `DenseRetriever` with the same `search()` API,
  then hybrid (reciprocal rank fusion) and compare on `eval/questions.jsonl`.
- **Grounding:** the prompt confines the model to numbered sources, demands citations, and fixes the
  refusal string. Source text is delimited and labelled as data to reduce prompt injection.
- **Testability:** the LLM client is injected, so tests run with a fake and no network.
- **Known limit, found by the eval:** "Who do I tell if I lose my laptop?" misses because the policy says *lost devices*; BM25 needs exact words. This is the motivating case for embeddings/hybrid retrieval. `policyrag eval --min-hit 0.8` works as a CI quality gate.
- **Other limits:** crude stemming, no reranker, evaluation set is small. Grow it before trusting the numbers.

## Next steps
Embeddings + hybrid retrieval, PDF/DOCX loaders, answer-quality eval (LLM-as-judge with a rubric),
a small FastAPI or Streamlit front end, and a SharePoint/Microsoft Graph document loader.
