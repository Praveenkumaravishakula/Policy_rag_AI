import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import app  # noqa: E402


def test_page_loads():
    assert b"Policy Q&amp;A" in app.test_client().get("/").data


def test_ask_returns_answer_and_sources():
    r = app.test_client().post("/", data={"question": "What is the hotel limit per night?"})
    assert r.status_code == 200 and b"8000" in r.data and b"expenses.md" in r.data


def test_empty_question_rejected():
    assert app.test_client().post("/", data={"question": "  "}).status_code == 400


def test_out_of_scope_says_not_found():
    r = app.test_client().post("/", data={"question": "recipe for chocolate cake"})
    assert b"couldn&#39;t find" in r.data or b"couldn't find" in r.data


def test_llm_failure_degrades(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    r = app.test_client().post("/", data={"question": "annual leave days", "use_llm": "on"})
    assert r.status_code == 200 and b"unavailable" in r.data
