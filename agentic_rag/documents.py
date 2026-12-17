"""Document loading and chunking.

Documents are plain-text files with lightweight section markers:

    # Section title
    Body text...

Each section becomes one or more chunks. Every chunk keeps a stable
citation id like ``acme_10k.md#risk-factors:0`` so answers can cite
exactly where a claim came from.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    citation_id: str
    source: str
    section: str
    text: str


@dataclass(frozen=True)
class Document:
    source: str
    sections: dict[str, str]  # section title -> body


def _slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def parse_document(source: str, raw: str) -> Document:
    sections: dict[str, str] = {}
    current = "Introduction"
    buf: list[str] = []
    for line in raw.splitlines():
        if line.startswith("# "):
            if buf:
                sections[current] = "\n".join(buf).strip()
            current = line[2:].strip()
            buf = []
        else:
            buf.append(line)
    if buf:
        sections[current] = "\n".join(buf).strip()
    return Document(source=source, sections={k: v for k, v in sections.items() if v})


def load_documents(directory: str | Path) -> list[Document]:
    path = Path(directory)
    docs = []
    for file in sorted(path.glob("*.md")) + sorted(path.glob("*.txt")):
        docs.append(parse_document(file.name, file.read_text(encoding="utf-8")))
    if not docs:
        raise FileNotFoundError(f"No .md/.txt documents found in {path}")
    return docs


def chunk_document(doc: Document, max_chars: int = 600) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section, body in doc.sections.items():
        paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
        piece, idx = "", 0
        for para in paragraphs:
            if piece and len(piece) + len(para) + 2 > max_chars:
                chunks.append(Chunk(f"{doc.source}#{_slug(section)}:{idx}", doc.source, section, piece))
                idx += 1
                piece = para
            else:
                piece = f"{piece}\n\n{para}" if piece else para
        if piece:
            chunks.append(Chunk(f"{doc.source}#{_slug(section)}:{idx}", doc.source, section, piece))
    return chunks


def chunk_documents(docs: list[Document]) -> list[Chunk]:
    return [chunk for doc in docs for chunk in chunk_document(doc)]
