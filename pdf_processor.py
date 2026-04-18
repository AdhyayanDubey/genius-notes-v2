"""PDF ingestion: PyMuPDF extraction + OCR fallback + smart cleaning + sectioning."""
from __future__ import annotations
import re
from collections import Counter
from dataclasses import dataclass
from typing import List, Tuple, Optional

import fitz  # PyMuPDF


@dataclass
class Section:
    title: str
    text: str
    page_start: int
    page_end: int


@dataclass
class ParsedDoc:
    name: str
    pages: List[str]            # cleaned per-page text
    full_text: str
    sections: List[Section]
    used_ocr: bool


# ---------- extraction ----------

def _extract_with_pymupdf(path: str) -> List[str]:
    pages: List[str] = []
    with fitz.open(path) as doc:
        for page in doc:
            pages.append(page.get_text("text") or "")
    return pages


def _ocr_pages(path: str) -> List[str]:
    """Best-effort OCR. Silently degrades if tesseract/poppler missing."""
    try:
        import pytesseract
        from pdf2image import convert_from_path
    except Exception:
        return []
    try:
        images = convert_from_path(path, dpi=200)
    except Exception:
        return []
    out = []
    for img in images:
        try:
            out.append(pytesseract.image_to_string(img))
        except Exception:
            out.append("")
    return out


def extract_pages(path: str) -> Tuple[List[str], bool]:
    """Return (pages, used_ocr). OCR runs only if normal extraction is empty."""
    pages = _extract_with_pymupdf(path)
    if sum(len(p.strip()) for p in pages) >= 200:
        return pages, False
    ocr_pages = _ocr_pages(path)
    if ocr_pages and sum(len(p.strip()) for p in ocr_pages) > sum(len(p.strip()) for p in pages):
        return ocr_pages, True
    return pages, False


# ---------- cleaning ----------

_PAGE_NUM_RE = re.compile(r"^\s*(page\s*)?\d{1,4}(\s*/\s*\d{1,4})?\s*$", re.I)
_HYPHEN_BREAK_RE = re.compile(r"(\w+)-\n(\w+)")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")


def _detect_repeating_lines(pages: List[str], min_ratio: float = 0.6) -> set:
    """Lines (header/footer) that appear on >= min_ratio of pages."""
    if len(pages) < 4:
        return set()
    counter: Counter = Counter()
    for p in pages:
        lines = [l.strip() for l in p.splitlines() if l.strip()]
        if not lines:
            continue
        for l in lines[:3] + lines[-3:]:
            if 3 <= len(l) <= 120:
                counter[l] += 1
    threshold = max(2, int(len(pages) * min_ratio))
    return {line for line, c in counter.items() if c >= threshold}


def clean_pages(pages: List[str]) -> List[str]:
    repeating = _detect_repeating_lines(pages)
    cleaned = []
    for p in pages:
        lines = []
        for raw in p.splitlines():
            s = raw.strip()
            if not s:
                lines.append("")
                continue
            if s in repeating:
                continue
            if _PAGE_NUM_RE.match(s):
                continue
            lines.append(raw)
        text = "\n".join(lines)
        # join hyphenated line breaks: "exam-\nple" -> "example"
        text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)
        # merge soft-wrapped lines (single \n between text) -> space; keep paragraph breaks
        text = re.sub(r"(?<=[a-z,;:])\n(?=[a-z])", " ", text)
        text = _MULTI_SPACE_RE.sub(" ", text)
        text = _MULTI_NL_RE.sub("\n\n", text)
        cleaned.append(text.strip())
    return cleaned


# ---------- section detection ----------

_HEADING_RE = re.compile(
    r"^("
    r"(?:chapter|section|part|unit|module|lesson)\s+[\w\d\.]+.*"
    r"|\d+(\.\d+)*\s+[A-Z][^\n]{2,80}"
    r"|[A-Z][A-Z0-9 \-:,&]{4,80}"
    r")$"
)


def detect_sections(pages: List[str]) -> List[Section]:
    sections: List[Section] = []
    current_title = "Introduction"
    current_buf: List[str] = []
    current_start = 1

    def flush(end_page: int):
        nonlocal current_buf
        if current_buf:
            sections.append(
                Section(
                    title=current_title.strip()[:120],
                    text="\n".join(current_buf).strip(),
                    page_start=current_start,
                    page_end=end_page,
                )
            )
            current_buf = []

    for i, page in enumerate(pages, start=1):
        for line in page.splitlines():
            s = line.strip()
            if s and len(s) < 100 and _HEADING_RE.match(s):
                flush(i)
                current_title = s
                current_start = i
            else:
                current_buf.append(line)
    flush(len(pages))
    if not sections:
        sections.append(
            Section("Document", "\n\n".join(pages).strip(), 1, len(pages))
        )
    return sections


# ---------- public API ----------

def parse_pdf(path: str, name: Optional[str] = None) -> ParsedDoc:
    raw_pages, used_ocr = extract_pages(path)
    cleaned = clean_pages(raw_pages)
    sections = detect_sections(cleaned)
    full = "\n\n".join(cleaned).strip()
    return ParsedDoc(
        name=name or path.rsplit("/", 1)[-1],
        pages=cleaned,
        full_text=full,
        sections=sections,
        used_ocr=used_ocr,
    )
