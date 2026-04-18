"""Chunked map-reduce summarization via local LLM."""
from __future__ import annotations
from typing import List
from llm import chat


def _split_chunks(text: str, max_chars: int = 6000) -> List[str]:
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks, buf, size = [], [], 0
    for p in paras:
        if size + len(p) > max_chars and buf:
            chunks.append("\n\n".join(buf))
            buf, size = [], 0
        buf.append(p)
        size += len(p) + 2
    if buf:
        chunks.append("\n\n".join(buf))
    return chunks or [text]


_MAP_SYSTEM = (
    "You are an expert academic summarizer. Produce dense, faithful summaries. "
    "Never invent facts. Preserve technical terms exactly."
)

_MAP_PROMPT = """Summarize the following section into 4-8 tight bullet points capturing
all key facts, definitions, and conclusions. Keep technical terms verbatim.

SECTION:
\"\"\"
{chunk}
\"\"\"
"""

_REDUCE_PROMPT = """You are merging partial summaries of one document into a single coherent study summary.

Produce TWO sections, separated by the line `===DETAILED===`:

1) A 3-sentence TL;DR (crisp, no fluff).
2) A "Detailed Summary" of 8-15 bullet points, organized logically, deduplicated,
   preserving all key facts. Use markdown bullets.

PARTIAL SUMMARIES:
\"\"\"
{joined}
\"\"\"
"""


def summarize(text: str, *, model: str | None = None, on_progress=None) -> dict:
    chunks = _split_chunks(text)
    partials: List[str] = []
    for i, c in enumerate(chunks, 1):
        if on_progress:
            on_progress(i - 1, len(chunks), f"Summarizing chunk {i}/{len(chunks)}")
        partials.append(chat(_MAP_PROMPT.format(chunk=c), system=_MAP_SYSTEM, model=model))
    if on_progress:
        on_progress(len(chunks), len(chunks) + 1, "Merging summary…")
    merged = chat(
        _REDUCE_PROMPT.format(joined="\n\n---\n\n".join(partials)),
        system=_MAP_SYSTEM,
        model=model,
        temperature=0.2,
    )
    if "===DETAILED===" in merged:
        tldr, detailed = merged.split("===DETAILED===", 1)
    else:
        # graceful fallback
        tldr, detailed = merged[:600], merged
    if on_progress:
        on_progress(len(chunks) + 1, len(chunks) + 1, "Done")
    return {"tldr": tldr.strip(), "detailed": detailed.strip(), "chunks": len(chunks)}
