"""Thin Ollama wrapper. All LLM intelligence in the app flows through here."""
from __future__ import annotations
import json
import os
import re
from typing import Iterable, Iterator, List, Optional

try:
    import ollama
except Exception:  # pragma: no cover
    ollama = None  # surfaced at runtime

DEFAULT_MODEL = os.environ.get("GENIUS_OLLAMA_MODEL", "llama3.1:8b")
DEFAULT_HOST = os.environ.get("GENIUS_OLLAMA_HOST", "http://localhost:11434")


class LLMUnavailable(RuntimeError):
    pass


def _client():
    if ollama is None:
        raise LLMUnavailable("The 'ollama' python package is not installed.")
    # ollama.Client honours OLLAMA_HOST via env, but be explicit
    return ollama.Client(host=DEFAULT_HOST)


def health_check(model: Optional[str] = None) -> tuple[bool, str]:
    try:
        c = _client()
        models = c.list().get("models", [])
        names = [m.get("model") or m.get("name") for m in models]
        target = model or DEFAULT_MODEL
        if target not in names and not any((n or "").startswith(target.split(":")[0]) for n in names):
            return False, f"Model '{target}' not pulled. Run: ollama pull {target}"
        return True, f"Ollama OK ({len(names)} models). Using: {target}"
    except LLMUnavailable as e:
        return False, str(e)
    except Exception as e:
        return False, f"Ollama not reachable at {DEFAULT_HOST}. Start it (ollama serve). [{e}]"


def chat(
    prompt: str,
    *,
    system: str = "You are a precise study-notes assistant.",
    model: Optional[str] = None,
    temperature: float = 0.2,
    num_ctx: int = 8192,
) -> str:
    c = _client()
    res = c.chat(
        model=model or DEFAULT_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        options={"temperature": temperature, "num_ctx": num_ctx},
    )
    return (res.get("message") or {}).get("content", "").strip()


def chat_stream(
    messages: List[dict],
    *,
    model: Optional[str] = None,
    temperature: float = 0.3,
    num_ctx: int = 8192,
) -> Iterator[str]:
    c = _client()
    stream = c.chat(
        model=model or DEFAULT_MODEL,
        messages=messages,
        stream=True,
        options={"temperature": temperature, "num_ctx": num_ctx},
    )
    for chunk in stream:
        msg = chunk.get("message") or {}
        piece = msg.get("content")
        if piece:
            yield piece


# ---------- robust JSON ----------

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def _extract_json(text: str):
    text = text.strip()
    m = _JSON_BLOCK_RE.search(text)
    if m:
        text = m.group(1).strip()
    # take the largest {...} or [...] span
    for opener, closer in (("{", "}"), ("[", "]")):
        if opener in text:
            start = text.find(opener)
            depth = 0
            for i in range(start, len(text)):
                if text[i] == opener:
                    depth += 1
                elif text[i] == closer:
                    depth -= 1
                    if depth == 0:
                        return json.loads(text[start : i + 1])
    return json.loads(text)


def chat_json(prompt: str, *, system: str = "Return ONLY valid JSON.", model: Optional[str] = None,
              temperature: float = 0.1, retries: int = 2):
    last_err = None
    for _ in range(retries + 1):
        raw = chat(prompt, system=system, model=model, temperature=temperature)
        try:
            return _extract_json(raw)
        except Exception as e:
            last_err = e
            prompt = prompt + "\n\nIMPORTANT: Output ONLY the JSON object/array, no prose."
    raise ValueError(f"LLM did not return valid JSON: {last_err}")
