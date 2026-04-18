"""Local RAG over multiple PDFs with FAISS + sentence-transformers + LLM answer."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple, Iterator
import re
import numpy as np
import faiss

from llm import chat_stream


@dataclass
class Chunk:
    doc: str
    page: int
    section: str
    text: str


@dataclass
class RAGIndex:
    chunks: List[Chunk] = field(default_factory=list)
    index: faiss.Index | None = None
    dim: int = 0

    def is_ready(self) -> bool:
        return self.index is not None and len(self.chunks) > 0


def _split(text: str, max_chars: int = 900, overlap: int = 150) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return [text] if text else []
    out, i = [], 0
    while i < len(text):
        out.append(text[i : i + max_chars])
        i += max_chars - overlap
    return out


def build_index(parsed_docs, embedder) -> RAGIndex:
    chunks: List[Chunk] = []
    for d in parsed_docs:
        for sec in d.sections:
            for piece in _split(sec.text):
                chunks.append(Chunk(doc=d.name, page=sec.page_start, section=sec.title, text=piece))
    if not chunks:
        return RAGIndex()
    embs = embedder.encode([c.text for c in chunks], normalize_embeddings=True, show_progress_bar=False)
    embs = np.asarray(embs, dtype="float32")
    idx = faiss.IndexFlatIP(embs.shape[1])
    idx.add(embs)
    return RAGIndex(chunks=chunks, index=idx, dim=embs.shape[1])


def retrieve(rag: RAGIndex, query: str, embedder, k: int = 6) -> List[Tuple[Chunk, float]]:
    if not rag.is_ready():
        return []
    q = embedder.encode([query], normalize_embeddings=True, show_progress_bar=False).astype("float32")
    scores, ids = rag.index.search(q, k)
    out = []
    for s, i in zip(scores[0], ids[0]):
        if 0 <= i < len(rag.chunks):
            out.append((rag.chunks[i], float(s)))
    return out


_RAG_SYSTEM = (
    "You answer strictly from the provided context excerpts. "
    "If the answer isn't in the context, say so. Cite sources inline as [Doc p.PAGE]."
)


def answer_stream(rag: RAGIndex, query: str, embedder, history: list, *, k: int = 6,
                  model: str | None = None) -> Iterator[str]:
    hits = retrieve(rag, query, embedder, k=k)
    ctx = "\n\n".join(
        f"[{c.doc} p.{c.page} — {c.section}]\n{c.text}" for c, _ in hits
    ) or "(no context)"
    user_msg = (
        f"Context excerpts:\n{ctx}\n\n"
        f"Question: {query}\n\n"
        f"Answer using ONLY the context. Cite as [DocName p.PAGE]."
    )
    msgs = [{"role": "system", "content": _RAG_SYSTEM}]
    for h in history[-6:]:
        msgs.append(h)
    msgs.append({"role": "user", "content": user_msg})
    yield from chat_stream(msgs, model=model, temperature=0.2)
