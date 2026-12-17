"""Coordinate retrieval, bounded evidence and validated sentence streaming."""

from dataclasses import dataclass, field
from time import perf_counter

from .citations import ABSTAIN, Claim, validate_line
from .config import Config, Problem
from .context_builder import Context, build_context
from .llm import response
from .query_processing import question, standalone
from .retriever import Search
from .session_manager import Session


@dataclass
class Turn:
    question: str
    mode: str
    search: Search
    context: Context
    claims: list[Claim] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    generation_ms: float | None = None
    total_ms: float = 0
    evidence_only: bool = False
    feedback: str = ""
    rejected: int = 0
    abstained: bool = False

    @property
    def answer(self) -> str:
        if self.evidence_only and self.context.sources:
            return "Retrieved passages are shown below. Generation is off."
        return "\n".join(claim.render(self.context) for claim in self.claims) or ABSTAIN


def generate(turn: Turn, c: Config, key: str, emit=None, provider=response):
    start = perf_counter()
    pending = ""

    def consume(line: str):
        if not line.strip():
            return
        if turn.abstained:
            turn.rejected += 1
            return
        if line.strip() == "UNKNOWN":
            if turn.claims:
                turn.rejected += 1
            turn.claims.clear()
            turn.abstained = True
            return
        claim = validate_line(line, turn.context, c.verify)
        if claim:
            turn.claims.append(claim)
            if emit:
                emit(turn.answer)
        else:
            turn.rejected += 1

    for delta in provider(turn.context, c, key, turn.usage):
        pending += delta
        while "\n" in pending:
            line, pending = pending.split("\n", 1)
            consume(line)
    consume(pending)
    turn.generation_ms = (perf_counter() - start) * 1000


def ask_question(
    session: Session,
    text: str,
    key: str = "",
    *,
    evidence_only: bool = False,
    rewrite: bool = True,
    emit=None,
    provider=response,
) -> Turn:
    start = perf_counter()
    c = session.config
    q = question(text, c)
    if not session.docs:
        raise Problem("Process at least one document first.")
    session.request()
    query = standalone(q, session.history, c) if rewrite else q
    results = session.search(query)
    ctx = build_context(query, results.hits, c)
    turn = Turn(q, c.mode, results, ctx, evidence_only=evidence_only)
    if ctx.sources and not evidence_only:
        generate(turn, c, key, emit, provider)
    turn.total_ms = (perf_counter() - start) * 1000
    session.history.append(turn)
    del session.history[:-30]
    return turn
