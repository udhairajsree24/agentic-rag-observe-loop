"""Optional LLM answer generation.

Without any API key the agent answers extractively (quotes the best
evidence sentences with citations) so the project runs fully offline.
Set OPENAI_API_KEY (and optionally OPENAI_MODEL / OPENAI_BASE_URL, which
also covers Azure OpenAI-compatible endpoints) to generate with an LLM.
The observe/verify loop runs identically either way — citations in the
generated answer are checked against the retrieved set, and invalid
citations are stripped and reported.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request

from .documents import Chunk


def llm_available() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY"))


def extractive_answer(question: str, chunks: list[Chunk]) -> str:
    lines = []
    for chunk in chunks[:3]:
        sentence = re.split(r"(?<=[.!?])\s+", chunk.text.replace("\n", " "))[0]
        lines.append(f"- {sentence.strip()} [{chunk.citation_id}]")
    return "Based on the retrieved evidence:\n" + "\n".join(lines)


def llm_answer(question: str, chunks: list[Chunk]) -> str:
    context = "\n\n".join(f"[{c.citation_id}] ({c.section}) {c.text}" for c in chunks)
    payload = {
        "model": os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        "messages": [
            {
                "role": "system",
                "content": (
                    "Answer only from the provided context. Cite every claim "
                    "with its [citation_id] exactly as given. If the context "
                    "does not answer the question, say so."
                ),
            },
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
        "temperature": 0,
    }
    base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    request = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
        },
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        data = json.loads(response.read())
    return data["choices"][0]["message"]["content"].strip()
