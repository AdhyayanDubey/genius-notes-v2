"""Caching helpers, ELI5 simplifier, PDF export."""
from __future__ import annotations
import io
import os
import re
from typing import List, Dict
import streamlit as st

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak
from reportlab.lib.units import inch
from reportlab.lib import colors


MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)


@st.cache_resource(show_spinner="Loading embedding model (one-time)…")
def load_embedder(name: str = "BAAI/bge-small-en-v1.5"):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name, cache_folder=MODELS_DIR)


# ---------- ELI5 simplifier (rule-based, runs locally with no model) ----------

_SWAPS = {
    r"\butilize[ds]?\b": "use",
    r"\bcommence[ds]?\b": "start",
    r"\bterminate[ds]?\b": "end",
    r"\bdemonstrate[ds]?\b": "show",
    r"\bsubsequent\b": "next",
    r"\bprior to\b": "before",
    r"\bin order to\b": "to",
    r"\bapproximately\b": "about",
    r"\bnumerous\b": "many",
    r"\bfacilitate[ds]?\b": "help",
    r"\bendeavor[ds]?\b": "try",
    r"\bnevertheless\b": "but",
    r"\btherefore\b": "so",
    r"\bconsequently\b": "so",
}


def eli5(text: str) -> str:
    out = text
    for pat, rep in _SWAPS.items():
        out = re.sub(pat, rep, out, flags=re.I)
    # split very long sentences on ", and " or "; "
    parts = []
    for sent in re.split(r"(?<=[.!?])\s+", out):
        if len(sent) > 180:
            sent = re.sub(r",\s+(and|but|while|whereas)\s+", ". ", sent)
        parts.append(sent)
    return " ".join(parts)


# ---------- PDF export ----------

def export_notes_pdf(*, title: str, tldr: str, detailed: str, key_points: List[str],
                     flashcards: List[Dict]) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, leftMargin=0.7 * inch, rightMargin=0.7 * inch,
                            topMargin=0.7 * inch, bottomMargin=0.7 * inch, title=title)
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=styles["Title"], textColor=colors.HexColor("#7c3aed"),
                        spaceAfter=12)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], textColor=colors.HexColor("#0f172a"))
    body = ParagraphStyle("body", parent=styles["BodyText"], leading=14)
    bullet = ParagraphStyle("bullet", parent=body, leftIndent=14, bulletIndent=2)

    flow = []
    flow.append(Paragraph(title, h1))
    flow.append(Paragraph("TL;DR", h2))
    flow.append(Paragraph(tldr.replace("\n", "<br/>"), body))
    flow.append(Spacer(1, 12))
    flow.append(Paragraph("Detailed Summary", h2))
    flow.append(Paragraph(detailed.replace("\n", "<br/>"), body))
    flow.append(Spacer(1, 12))

    flow.append(Paragraph("Key Points", h2))
    for kp in key_points:
        flow.append(Paragraph(f"• {kp}", bullet))
    flow.append(PageBreak())

    flow.append(Paragraph("Flashcards", h2))
    for i, c in enumerate(flashcards, 1):
        flow.append(Paragraph(f"<b>Q{i} ({c.get('topic','')}, {c.get('difficulty','')}):</b> {c['q']}", body))
        flow.append(Paragraph(f"<b>A:</b> {c['a']}", body))
        flow.append(Spacer(1, 6))

    doc.build(flow)
    return buf.getvalue()
