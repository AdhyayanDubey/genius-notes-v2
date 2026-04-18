"""LLM-generated flashcards with difficulty + topic tags."""
from __future__ import annotations
from typing import List, Dict
from llm import chat_json


_FC_PROMPT = """You are creating high-quality study flashcards from the document below.
Generate {n} flashcards. Each card MUST be answerable purely from the document.

Mix card styles: definition, concept, why/how, contrast, example.
Avoid trivial yes/no. Keep questions concise; answers 1-3 sentences.

Return ONLY JSON:
{{"cards": [
  {{"q": "...", "a": "...", "topic": "short tag", "difficulty": "easy|medium|hard"}}
]}}

DOCUMENT:
\"\"\"
{text}
\"\"\"
"""


def _truncate(text: str, max_chars: int = 14000) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars // 2] + "\n...\n" + text[-max_chars // 2 :]


def generate_flashcards(text: str, *, n: int = 18, model: str | None = None) -> List[Dict]:
    data = chat_json(_FC_PROMPT.format(text=_truncate(text), n=n), model=model)
    cards = data.get("cards") or []
    out = []
    seen = set()
    for c in cards:
        q = (c.get("q") or "").strip()
        a = (c.get("a") or "").strip()
        if not q or not a:
            continue
        key = q.lower()[:80]
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "q": q,
            "a": a,
            "topic": (c.get("topic") or "general").strip()[:40],
            "difficulty": (c.get("difficulty") or "medium").strip().lower(),
        })
    return out[:n]
