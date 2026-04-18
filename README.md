# GeniusNotes AI — Premium Offline Edition

Turn messy PDFs into clean, structured study material. **100% offline.** Powered by a local LLM via [Ollama](https://ollama.com).

## ✨ Features

- **Multi-PDF ingestion** with PyMuPDF + automatic OCR fallback (pytesseract) for scanned docs
- **Smart cleaning**: removes headers/footers/page numbers, merges soft-wrapped lines, detects sections
- **LLM-powered intelligence** via Ollama (default: `llama3.1:8b`)
  - TL;DR + detailed summary
  - Ranked key points (LLM + embedding-based MMR)
  - High-quality flashcards (Q/A) with difficulty
- **Chat with your PDFs** — local RAG over FAISS + `BAAI/bge-small-en-v1.5` embeddings
- **Graded quiz mode** with **SM-2 spaced repetition**
- **Concept map** — entity/relation extraction → interactive graph (pyvis)
- **Premium UI**: dark mode, ELI5 toggle, progress, PDF export
- **Fully offline** after first model pull. No APIs. No telemetry.

## 🚀 Quick Start

### 1. Install Ollama (one time)
- macOS / Linux: https://ollama.com/download
- Then pull the brain:
  ```bash
  ollama pull llama3.1:8b
  ```
  (Lighter option: `ollama pull qwen2.5:3b`)

Make sure Ollama is running (`ollama serve` runs automatically on install).

### 2. Install Python deps
```bash
python3 -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. (Optional) Install Tesseract for OCR on scanned PDFs
- macOS: `brew install tesseract poppler`
- Ubuntu: `sudo apt install tesseract-ocr poppler-utils`
- Windows: https://github.com/UB-Mannheim/tesseract/wiki

If skipped, scanned PDFs simply won't OCR — text PDFs still work.

### 4. Run
```bash
streamlit run app.py
```

First upload also downloads the embedding model (~130 MB) into `./models/`. After that → fully offline.

## 🧠 Configuration

Edit the sidebar in-app, or set env vars:
- `GENIUS_OLLAMA_MODEL` (default `llama3.1:8b`)
- `GENIUS_OLLAMA_HOST` (default `http://localhost:11434`)
- `GENIUS_EMBED_MODEL` (default `BAAI/bge-small-en-v1.5`)

## 📁 Layout

```
genius-notes/
├── app.py                  # Streamlit UI (tabs, sidebar, theming)
├── pdf_processor.py        # PyMuPDF + OCR + cleaning + sectioning
├── llm.py                  # Ollama client wrapper (chat, JSON, streaming)
├── summarizer.py           # Chunked map-reduce summary via LLM
├── keypoints.py            # LLM extraction + embedding MMR rerank
├── flashcards.py           # LLM-generated Q/A with difficulty
├── rag.py                  # FAISS index + retrieve + cite
├── quiz.py                 # SM-2 spaced repetition state machine
├── conceptmap.py           # LLM relation extraction → pyvis graph
├── utils.py                # Caching, ELI5, PDF export
├── models/                 # populated on first run
├── data/                   # quiz state + persisted indexes
├── requirements.txt
└── README.md
```

## 🔒 Offline Guarantee

After step 1–3 the app makes **zero outbound calls**. Ollama runs locally on `localhost:11434`. The embedding model is cached locally. FAISS is local. Everything stays on your machine.
