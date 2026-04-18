"""LLM extraction of key insights, then embedding-based MMR rerank for diversity."""
from __future__ import annotations
from typing import List
import numpy as np
from llm import chat_json


_KP_PROMPT = """From the document below, extract the 25 most important, self-contained key insights.
Each insight: a single declarative sentence, factual, non-redundant.

Return ONLY JSON of the form:
{{"insights": ["...", "...", ...]}}

DOCUMENT:
\"\"\"
{text}
\"\"\"
"""


def _truncate(text: str, max_chars: int = 14000) -> str:
    if len(text) <= max_chars:
        return text
    head = text[: max_chars // 2]
    tail = text[-max_chars // 2 :]
    return head + "\n...\n" + tail


def _mmr(embeddings: np.ndarray, k: int, lambda_: float = 0.7) -> List[int]:
    """Maximal Marginal Relevance over self-similarity (no query → use centroid)."""
    n = embeddings.shape[0]
    if n <= k:
        return list(range(n))
    # normalize
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-9
    E = embeddings / norms
    centroid = E.mean(axis=0)
    centroid /= np.linalg.norm(centroid) + 1e-9
    rel = E @ centroid  # relevance to overall topic
    selected: List[int] = []
    candidates = list(range(n))
    while len(selected) < k and candidates:
        if not selected:
            i = int(np.argmax(rel[candidates]))
            selected.append(candidates.pop(i))
            continue
        sub = E[candidates]
        sel_E = E[selected]
        sim_to_sel = sub @ sel_E.T
        diversity_penalty = sim_to_sel.max(axis=1)
        score = lambda_ * rel[candidates] - (1 - lambda_) * diversity_penalty
        i = int(np.argmax(score))
        selected.append(candidates.pop(i))
    return selected


def extract_key_points(text: str, *, embedder, top_k: int = 12, model: str | None = None) -> List[str]:
    data = chat_json(_KP_PROMPT.format(text=_truncate(text)), model=model)
    insights = [s.strip() for s in (data.get("insights") or []) if isinstance(s, str) and s.strip()]
    if not insights:
        return []
    if len(insights) <= top_k:
        return insights
    emb = embedder.encode(insights, normalize_embeddings=True, show_progress_bar=False)
    idxs = _mmr(np.asarray(emb), k=top_k, lambda_=0.72)
    return [insights[i] for i in idxs]
