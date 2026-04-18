"""LLM relation extraction → interactive pyvis graph."""
from __future__ import annotations
from typing import List, Dict, Tuple
import os
import tempfile
from llm import chat_json


_REL_PROMPT = """Extract a knowledge graph from the document. Identify the most important
entities (concepts, people, methods, theories, systems) and the relations between them.

Return ONLY JSON:
{{
  "nodes": [{{"id": "Entity Name", "type": "concept|person|method|system|theory|other"}}],
  "edges": [{{"source": "Entity A", "target": "Entity B", "label": "verb phrase"}}]
}}

Limits: max 25 nodes, max 40 edges. Use concise canonical names. No duplicates.

DOCUMENT:
\"\"\"
{text}
\"\"\"
"""


def _truncate(text: str, max_chars: int = 14000) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars // 2] + "\n...\n" + text[-max_chars // 2 :]


def extract_graph(text: str, *, model: str | None = None) -> Dict:
    data = chat_json(_REL_PROMPT.format(text=_truncate(text)), model=model)
    nodes = data.get("nodes") or []
    edges = data.get("edges") or []
    # dedupe nodes
    seen = {}
    for n in nodes:
        nid = (n.get("id") or "").strip()
        if nid and nid not in seen:
            seen[nid] = (n.get("type") or "concept").strip()
    valid_edges = []
    for e in edges:
        s = (e.get("source") or "").strip()
        t = (e.get("target") or "").strip()
        if s in seen and t in seen and s != t:
            valid_edges.append({"source": s, "target": t, "label": (e.get("label") or "").strip()[:40]})
    return {"nodes": [{"id": k, "type": v} for k, v in seen.items()], "edges": valid_edges}


_TYPE_COLORS = {
    "concept": "#7c3aed",
    "person": "#0ea5e9",
    "method": "#10b981",
    "system": "#f59e0b",
    "theory": "#ef4444",
    "other": "#64748b",
}


def render_graph_html(graph: Dict, *, dark: bool = True) -> str:
    from pyvis.network import Network
    bg = "#0b1020" if dark else "#ffffff"
    fg = "#e5e7eb" if dark else "#0f172a"
    net = Network(height="600px", width="100%", bgcolor=bg, font_color=fg, directed=True, cdn_resources="in_line")
    net.barnes_hut(spring_length=180, gravity=-12000)
    for n in graph.get("nodes", []):
        color = _TYPE_COLORS.get(n.get("type", "concept"), "#7c3aed")
        net.add_node(n["id"], label=n["id"], color=color, title=n.get("type", ""))
    for e in graph.get("edges", []):
        net.add_edge(e["source"], e["target"], label=e.get("label", ""), arrows="to")
    fd, path = tempfile.mkstemp(suffix=".html")
    os.close(fd)
    net.write_html(path, notebook=False, open_browser=False)
    with open(path, "r", encoding="utf-8") as f:
        html = f.read()
    try: os.remove(path)
    except OSError: pass
    return html
