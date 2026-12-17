import re

from .config import Config, Problem
from .document_loader import clean

FOLLOW = re.compile(
    r"\b(it|its|that|this|those|them|these|they|previous year|same period|former|latter)\b|^(and |what about|how about|compared with|why\??$)",
    re.I,
)


def question(text: str, c: Config) -> str:
    q = " ".join(clean(text).split())
    if not q:
        raise Problem("Enter a non-empty question.")
    if len(q) > c.max_question:
        raise Problem("Question is too long.")
    return q


def standalone(text: str, history: list, c: Config) -> str:
    q = question(text, c)
    if not c.history or not history or not FOLLOW.search(q):
        return q
    previous = []
    for turn in reversed(history[-c.history :]):
        previous.append(turn.question[:240])
        if not FOLLOW.search(turn.question):
            break
    context = " ".join(reversed(previous))
    if "previous year" in q.lower():
        years = re.findall(r"\b(?:19|20)\d\d\b", context)
        if years:
            context += f" ({int(years[-1]) - 1})"
    return f"Regarding {context[-400:]} — {q}"
