from types import SimpleNamespace

import pytest

from policyrag.answerer import NOT_FOUND, ClaudeAnswerer, ExtractiveAnswerer, build_prompt
from policyrag.chunker import chunk_text, load_directory
from policyrag.cli import main
from policyrag.evaluate import evaluate, load_questions
from policyrag.retriever import BM25Retriever, tokenize

DOCS = "sample_docs"


@pytest.fixture(scope="module")
def retriever():
    return BM25Retriever(load_directory(DOCS))


def test_tokenize_drops_stopwords_and_plurals():
    assert tokenize("How many days of Leaves?") == ["many", "day", "leave"]


def test_chunker_keeps_headings_and_respects_size():
    text = "# Title\n\n## A\n" + "\n\n".join(["word " * 50] * 4)
    chunks = chunk_text("f.md", text, max_words=120)
    assert all(c.heading == "A" for c in chunks)
    assert len(chunks) == 2 and all(len(c.text.split()) <= 120 for c in chunks)


def test_load_directory_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_directory(tmp_path / "nope")
    with pytest.raises(ValueError):
        load_directory(tmp_path)


def test_retrieval_finds_right_doc(retriever):
    top = retriever.search("how many days of annual leave", k=1)[0]
    assert top.chunk.source == "leave_policy.md"
    assert retriever.search("chocolate cake recipe") == []


def test_extractive_answer_cites_sources(retriever):
    q = "What is the hotel cap per night?"
    ans = ExtractiveAnswerer().answer(q, retriever.search(q))
    assert "8000" in ans.text and "[1]" in ans.text


def test_extractive_not_found(retriever):
    assert ExtractiveAnswerer().answer("unrelated", []).text == NOT_FOUND


def test_claude_answerer_with_fake_client(retriever):
    calls = {}

    class FakeMessages:
        def create(self, **kw):
            calls.update(kw)
            return SimpleNamespace(content=[SimpleNamespace(type="text", text="24 days [1]")])

    q = "How many days of annual leave?"
    hits = retriever.search(q)
    ans = ClaudeAnswerer(client=SimpleNamespace(messages=FakeMessages())).answer(q, hits)
    assert ans.text == "24 days [1]"
    assert "ONLY" in calls["system"] and "<sources>" in calls["messages"][0]["content"]
    assert build_prompt(q, hits).endswith(q)


def test_eval_meets_quality_bar(retriever):
    res = evaluate(retriever, load_questions("eval/questions.jsonl"), k=3)
    assert res.hit_at_k >= 0.9 and res.mrr >= 0.8, res.misses


def test_out_of_scope_returns_nothing(retriever):
    assert retriever.search("What is the recipe for chocolate cake?") == []


def test_cli(capsys):
    assert main(["--docs", DOCS, "ask", "When are inactive sites archived?"]) == 0
    assert "archived" in capsys.readouterr().out
    assert main(["--docs", DOCS, "eval"]) == 0
    assert main(["--docs", "missing", "ask", "x"]) == 2
