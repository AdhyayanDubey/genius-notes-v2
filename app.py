"""GeniusNotes AI — Streamlit UI (premium offline edition)."""
from __future__ import annotations
import os
import tempfile
import time
from typing import List

import streamlit as st
import streamlit.components.v1 as components

from pdf_processor import parse_pdf, ParsedDoc
from llm import health_check, DEFAULT_MODEL
from summarizer import summarize
from keypoints import extract_key_points
from flashcards import generate_flashcards
from rag import build_index, answer_stream, RAGIndex
from quiz import init_state, due_cards, sm2_update, grade_answer, save_state, load_state
from conceptmap import extract_graph, render_graph_html
from utils import load_embedder, eli5, export_notes_pdf, DATA_DIR

st.set_page_config(page_title="GeniusNotes AI", page_icon="🧠", layout="wide",
                   initial_sidebar_state="expanded")

# ---------- styling ----------
def inject_css(dark: bool):
    bg = "#0b1020" if dark else "#f7f7fb"
    panel = "#121a33" if dark else "#ffffff"
    text = "#e5e7eb" if dark else "#0f172a"
    accent = "#7c3aed"
    accent2 = "#22d3ee"
    st.markdown(f"""
    <style>
      .stApp {{ background: radial-gradient(1200px 600px at 0% 0%, {accent}22 0%, transparent 60%),
                          radial-gradient(900px 500px at 100% 0%, {accent2}22 0%, transparent 60%),
                          {bg}; color: {text}; }}
      section[data-testid="stSidebar"] {{ background: {panel}; }}
      .gn-hero {{ font-size: 2rem; font-weight: 800; letter-spacing: -.02em;
                  background: linear-gradient(90deg, {accent}, {accent2});
                  -webkit-background-clip: text; -webkit-text-fill-color: transparent; }}
      .gn-sub {{ opacity: .75; margin-top:-6px; }}
      .gn-card {{ background: {panel}; border: 1px solid #ffffff14; border-radius: 14px;
                  padding: 18px; box-shadow: 0 10px 30px #0003; }}
      .gn-pill {{ display:inline-block; padding: 2px 10px; border-radius: 999px;
                  font-size: 12px; background: {accent}26; color: {accent}; margin-right:6px; }}
      .gn-muted {{ opacity:.7; font-size: 12px; }}
      .stButton>button {{ border-radius: 10px; border: 1px solid {accent}55; }}
      .stTabs [data-baseweb="tab"] {{ font-weight:600; }}
    </style>
    """, unsafe_allow_html=True)


# ---------- state ----------
ss = st.session_state
ss.setdefault("docs", [])              # List[ParsedDoc]
ss.setdefault("summary", None)
ss.setdefault("key_points", [])
ss.setdefault("flashcards", [])
ss.setdefault("rag", RAGIndex())
ss.setdefault("chat", [])              # list of {role, content}
ss.setdefault("quiz_state", [])
ss.setdefault("quiz_idx", 0)
ss.setdefault("graph", None)
ss.setdefault("dark", True)
ss.setdefault("eli5", False)

# ---------- sidebar ----------
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    ss.dark = st.toggle("Dark mode", value=ss.dark)
    ss.eli5 = st.toggle("ELI5 mode", value=ss.eli5, help="Simplify language")
    model = st.text_input("Ollama model", value=os.environ.get("GENIUS_OLLAMA_MODEL", DEFAULT_MODEL))
    os.environ["GENIUS_OLLAMA_MODEL"] = model
    ok, msg = health_check(model)
    (st.success if ok else st.error)(msg)
    st.caption("Run `ollama pull <model>` if missing.")
    st.divider()
    st.markdown("### 📁 Documents")
    uploads = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)
    process_btn = st.button("🚀 Process documents", use_container_width=True, type="primary",
                            disabled=not uploads)

inject_css(ss.dark)

# ---------- header ----------
st.markdown('<div class="gn-hero">GeniusNotes AI</div>', unsafe_allow_html=True)
st.markdown('<div class="gn-sub">Premium offline study brain · powered by your local LLM</div>',
            unsafe_allow_html=True)
st.write("")

# ---------- ingestion ----------
def _save_uploads_to_tmp(files) -> List[tuple]:
    paths = []
    for f in files:
        suf = ".pdf"
        fd, p = tempfile.mkstemp(suffix=suf)
        with os.fdopen(fd, "wb") as out:
            out.write(f.read())
        paths.append((p, f.name))
    return paths


if process_btn and uploads:
    with st.status("Parsing PDFs…", expanded=True) as status:
        docs: List[ParsedDoc] = []
        for path, name in _save_uploads_to_tmp(uploads):
            st.write(f"📄 {name}")
            d = parse_pdf(path, name=name)
            tag = " (OCR)" if d.used_ocr else ""
            st.write(f"   → {len(d.pages)} pages, {len(d.sections)} sections{tag}")
            docs.append(d)
        ss.docs = docs

        embedder = load_embedder()
        st.write("🔎 Building RAG index…")
        ss.rag = build_index(docs, embedder)
        st.write(f"   → {len(ss.rag.chunks)} chunks indexed")

        combined = "\n\n".join(d.full_text for d in docs)

        st.write("🧠 Summarizing with LLM…")
        prog = st.progress(0.0)
        def on_prog(i, n, _msg):
            prog.progress(min(1.0, (i + 1) / max(1, n)))
        ss.summary = summarize(combined, model=model, on_progress=on_prog)

        st.write("🎯 Extracting key points…")
        ss.key_points = extract_key_points(combined, embedder=embedder, top_k=12, model=model)

        st.write("🃏 Generating flashcards…")
        ss.flashcards = generate_flashcards(combined, n=18, model=model)
        ss.quiz_state = init_state(ss.flashcards)
        ss.quiz_idx = 0

        ss.graph = None  # lazy
        ss.chat = []
        status.update(label="Ready ✨", state="complete")

# ---------- empty state ----------
if not ss.docs:
    st.markdown(
        '<div class="gn-card">👋 Upload one or more PDFs in the sidebar, then click '
        '<b>Process documents</b>. Make sure <code>ollama serve</code> is running.</div>',
        unsafe_allow_html=True)
    st.stop()

# ---------- tabs ----------
tab_sum, tab_kp, tab_fc, tab_chat, tab_quiz, tab_map, tab_export = st.tabs(
    ["📝 Summary", "🎯 Key Points", "🃏 Flashcards", "💬 Chat", "🧪 Quiz", "🕸️ Concept Map", "⬇️ Export"]
)

# Summary
with tab_sum:
    s = ss.summary or {}
    tldr = s.get("tldr", "")
    detailed = s.get("detailed", "")
    if ss.eli5:
        tldr, detailed = eli5(tldr), eli5(detailed)
    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown('<div class="gn-card"><b>TL;DR</b></div>', unsafe_allow_html=True)
        st.write(tldr)
    with c2:
        st.markdown('<div class="gn-card"><b>Detailed Summary</b></div>', unsafe_allow_html=True)
        st.markdown(detailed)

# Key points
with tab_kp:
    if not ss.key_points:
        st.info("No key points extracted.")
    for i, kp in enumerate(ss.key_points, 1):
        text = eli5(kp) if ss.eli5 else kp
        st.markdown(f"**{i}.** {text}")

# Flashcards
with tab_fc:
    for i, c in enumerate(ss.flashcards, 1):
        with st.expander(f"Q{i} · {c['topic']} · {c['difficulty']} — {c['q']}"):
            st.write(eli5(c["a"]) if ss.eli5 else c["a"])

# Chat (RAG)
with tab_chat:
    st.markdown('<div class="gn-card">Ask anything about your uploaded PDFs. Answers cite sources.</div>',
                unsafe_allow_html=True)
    for m in ss.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
    q = st.chat_input("Ask a question…")
    if q:
        ss.chat.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            placeholder = st.empty()
            acc = ""
            embedder = load_embedder()
            try:
                for piece in answer_stream(ss.rag, q, embedder, ss.chat, model=model):
                    acc += piece
                    placeholder.markdown(acc + "▌")
                placeholder.markdown(acc)
            except Exception as e:
                acc = f"⚠️ {e}"
                placeholder.error(acc)
        ss.chat.append({"role": "assistant", "content": acc})

# Quiz
with tab_quiz:
    state = ss.quiz_state
    if not state:
        st.info("No flashcards yet.")
    else:
        due = due_cards(state)
        st.markdown(
            f'<span class="gn-pill">Due: {len(due)}</span>'
            f'<span class="gn-pill">Total: {len(state)}</span>',
            unsafe_allow_html=True)
        if not due:
            st.success("🎉 No cards due. Come back later (SM-2).")
        else:
            ss.quiz_idx = ss.quiz_idx % len(due)
            card = due[ss.quiz_idx]
            st.markdown(f"### {card.q}")
            ans = st.text_area("Your answer", key=f"ans_{ss.quiz_idx}_{card.q[:20]}", height=120)
            cols = st.columns([1, 1, 1, 1])
            with cols[0]:
                if st.button("✅ Grade with AI", use_container_width=True):
                    res = grade_answer(card.q, card.a, ans, model=model)
                    st.session_state["last_grade"] = res
                    sm2_update(card, int(res.get("grade", 3)))
                    save_state(state, os.path.join(DATA_DIR, "quiz_state.json"))
            with cols[1]:
                if st.button("👀 Show answer", use_container_width=True):
                    st.info(card.a)
            with cols[2]:
                if st.button("⏭️ Skip", use_container_width=True):
                    ss.quiz_idx += 1
                    st.rerun()
            with cols[3]:
                if st.button("🔁 Reset progress", use_container_width=True):
                    ss.quiz_state = init_state(ss.flashcards)
                    ss.quiz_idx = 0
                    st.rerun()
            res = st.session_state.get("last_grade")
            if res:
                v = res.get("verdict", "")
                color = {"correct": "✅", "partial": "🟡", "incorrect": "❌"}.get(v, "📝")
                st.markdown(f"**{color} {v.title()}** — grade {res.get('grade')}/5")
                st.caption(res.get("feedback", ""))

# Concept map
with tab_map:
    if st.button("🧬 Build / refresh concept map", type="primary"):
        with st.spinner("Extracting entities & relations via LLM…"):
            combined = "\n\n".join(d.full_text for d in ss.docs)
            ss.graph = extract_graph(combined, model=model)
    if ss.graph:
        n_nodes = len(ss.graph.get("nodes", []))
        n_edges = len(ss.graph.get("edges", []))
        st.caption(f"{n_nodes} nodes · {n_edges} edges")
        html = render_graph_html(ss.graph, dark=ss.dark)
        components.html(html, height=620, scrolling=True)
    else:
        st.info("Click the button to generate a concept map from your documents.")

# Export
with tab_export:
    title = " + ".join(d.name for d in ss.docs)[:80] or "GeniusNotes"
    s = ss.summary or {}
    pdf_bytes = export_notes_pdf(
        title=f"GeniusNotes — {title}",
        tldr=s.get("tldr", ""),
        detailed=s.get("detailed", ""),
        key_points=ss.key_points,
        flashcards=ss.flashcards,
    )
    st.download_button("⬇️ Download notes as PDF", pdf_bytes,
                       file_name="genius-notes.pdf", mime="application/pdf",
                       use_container_width=True, type="primary")
