from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    source: str      # file name
    heading: str     # nearest markdown heading, gives the chunk context
    text: str

    @property
    def full_text(self) -> str:
        return f"{self.heading}\n{self.text}" if self.heading else self.text


def chunk_text(source: str, text: str, max_words: int = 120) -> list[Chunk]:
    """Split markdown/plain text into heading-aware chunks of roughly `max_words` words.

    Paragraphs are kept whole so sentences are never cut in half.
    """
    chunks: list[Chunk] = []
    heading, buf, count = "", [], 0

    def flush():
        nonlocal buf, count
        if buf:
            chunks.append(Chunk(source, heading, "\n".join(buf)))
        buf, count = [], 0

    for para in re.split(r"\n\s*\n", text.strip()):
        para = para.strip()
        if not para:
            continue
        # A heading may sit directly above its body with no blank line between them.
        lines = para.split("\n")
        while lines and lines[0].lstrip().startswith("#"):
            flush()
            heading = lines.pop(0).lstrip("# ").strip()
        para = "\n".join(lines).strip()
        if not para:
            continue
        words = len(para.split())
        if buf and count + words > max_words:
            flush()
        buf.append(para)
        count += words
    flush()
    return chunks


def load_directory(path: str | Path, max_words: int = 120) -> list[Chunk]:
    root = Path(path)
    if not root.is_dir():
        raise FileNotFoundError(f"Docs folder not found: {root}")
    chunks: list[Chunk] = []
    for f in sorted(root.rglob("*")):
        if f.suffix.lower() in {".md", ".txt"}:
            chunks.extend(chunk_text(f.name, f.read_text(encoding="utf-8"), max_words))
    if not chunks:
        raise ValueError(f"No .md or .txt documents found in {root}")
    return chunks
