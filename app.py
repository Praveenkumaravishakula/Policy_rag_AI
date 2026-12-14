"""Browser front end for policy-rag.

Run:  python app.py   ->  http://127.0.0.1:5000
Env:  POLICYRAG_DOCS  folder of .md/.txt files (default: ./sample_docs)
      ANTHROPIC_API_KEY  enables the "Use Claude" option
"""
import os
from pathlib import Path

from flask import Flask, render_template, request

from policyrag.answerer import ClaudeAnswerer, ExtractiveAnswerer
from policyrag.chunker import load_directory
from policyrag.retriever import BM25Retriever

HERE = Path(__file__).parent
DOCS = os.environ.get("POLICYRAG_DOCS", str(HERE / "sample_docs"))

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024
_retriever = None


def get_retriever() -> BM25Retriever:
    global _retriever
    if _retriever is None:
        _retriever = BM25Retriever(load_directory(DOCS))
    return _retriever


@app.route("/", methods=["GET", "POST"])
def index():
    ctx = {"llm_ready": bool(os.environ.get("ANTHROPIC_API_KEY")), "docs": Path(DOCS).name}
    if request.method == "POST":
        question = request.form.get("question", "").strip()
        ctx["question"] = question
        if not question:
            ctx["error"] = "Please type a question."
            return render_template("ask.html", **ctx), 400
        hits = get_retriever().search(question, k=3)
        try:
            if request.form.get("use_llm"):
                answerer = app.config.get("LLM_ANSWERER") or ClaudeAnswerer()
            else:
                answerer = ExtractiveAnswerer()
            ctx["answer"] = answerer.answer(question, hits)
        except Exception:
            app.logger.exception("answer failed")
            ctx["error"] = "Claude is unavailable (check ANTHROPIC_API_KEY and that 'anthropic' is installed)."
    return render_template("ask.html", **ctx)


if __name__ == "__main__":
    app.run(debug=True)
