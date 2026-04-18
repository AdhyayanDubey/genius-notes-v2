"""SM-2 spaced repetition + LLM-graded free-text answers."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import json
import os

from llm import chat_json


@dataclass
class CardState:
    q: str
    a: str
    topic: str = "general"
    difficulty: str = "medium"
    ef: float = 2.5         # easiness factor
    interval: int = 0       # days
    reps: int = 0
    due: str = ""           # ISO date
    last_grade: Optional[int] = None  # 0..5

    def to_dict(self): return asdict(self)


def init_state(cards: List[Dict]) -> List[CardState]:
    today = datetime.utcnow().date().isoformat()
    return [CardState(q=c["q"], a=c["a"], topic=c.get("topic", "general"),
                      difficulty=c.get("difficulty", "medium"), due=today) for c in cards]


def due_cards(state: List[CardState]) -> List[CardState]:
    today = datetime.utcnow().date()
    return [s for s in state if (datetime.fromisoformat(s.due).date() if s.due else today) <= today]


# ---------- SM-2 ----------

def sm2_update(card: CardState, grade: int) -> CardState:
    grade = max(0, min(5, grade))
    if grade < 3:
        card.reps = 0
        card.interval = 1
    else:
        if card.reps == 0:
            card.interval = 1
        elif card.reps == 1:
            card.interval = 6
        else:
            card.interval = max(1, round(card.interval * card.ef))
        card.reps += 1
    card.ef = max(1.3, card.ef + (0.1 - (5 - grade) * (0.08 + (5 - grade) * 0.02)))
    card.due = (datetime.utcnow().date() + timedelta(days=card.interval)).isoformat()
    card.last_grade = grade
    return card


# ---------- LLM grading ----------

_GRADE_PROMPT = """Grade the student's answer against the reference.

Question: {q}
Reference answer: {ref}
Student answer: {ans}

Return ONLY JSON:
{{"grade": 0-5, "verdict": "correct|partial|incorrect", "feedback": "1-2 sentences"}}

Guidance: 5=perfect, 4=mostly right, 3=core idea present, 2=partial, 1=poor, 0=blank/wrong.
"""


def grade_answer(question: str, reference: str, student: str, *, model: str | None = None) -> Dict:
    if not student.strip():
        return {"grade": 0, "verdict": "incorrect", "feedback": "No answer provided."}
    try:
        return chat_json(_GRADE_PROMPT.format(q=question, ref=reference, ans=student), model=model)
    except Exception as e:
        return {"grade": 3, "verdict": "partial", "feedback": f"(auto-grade fallback: {e})"}


# ---------- persistence ----------

def save_state(state: List[CardState], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump([c.to_dict() for c in state], f, indent=2)


def load_state(path: str) -> List[CardState]:
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [CardState(**c) for c in json.load(f)]
