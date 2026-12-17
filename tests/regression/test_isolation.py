from dataclasses import replace

import pytest

from core.citations import ABSTAIN
from core.config import MINI, Config, Problem
from core.rag_pipeline import ask_question
from core.session_manager import Session


def test_multiple_sessions_and_deadline(loaded):
    other = Session(Config(mode="bm25"))
    other.process_file([("a.txt", b"Red cars are expensive")])
    ask_question(other, "red", evidence_only=True)
    assert not loaded.history and "cars" not in loaded.search("red").hits[0].text
    assert len(other.search("red").hits) == 1
    assert other.expire(other.touched + 1801)
    assert not other.docs and not other.history and other.index is None
    assert len(loaded.docs) == 2


def test_duplicate_rerun_removal_and_clear(loaded):
    index = loaded.index
    enc = loaded.encoder
    assert enc.calls == 2
    assert loaded.process_file([("copy.txt", b"Red apples cost 20 rupees in 2024.")]) == 0
    loaded.configure(replace(loaded.config, mode="dense"))
    assert enc.calls == 2 and loaded.index is index
    ask_question(loaded, "red", evidence_only=True)
    assert loaded.history
    loaded.remove(next(iter(loaded.docs)))
    assert not loaded.history and enc.calls == 3
    assert all(hit.source.name != "a.txt" for hit in loaded.search("red").hits)
    loaded.clear()
    assert not loaded.docs and loaded.encoder is None
    with pytest.raises(Problem):
        ask_question(loaded, "blue", evidence_only=True)


def test_change_model_rebuilds_only_on_change(loaded):
    old = loaded.encoder
    loaded.configure(replace(loaded.config, embedding=MINI))
    assert loaded.encoder is not old and loaded.encoder.calls == 2
    loaded.process_file([("c.md", b"extra file")])
    assert loaded.encoder.calls == 3
    with pytest.raises(Problem):
        loaded.search("red", Config())


def test_transactional_upload(loaded):
    prior = loaded.index
    with pytest.raises(Problem):
        loaded.process_file([("c.txt", b"new document"), ("d.pdf", b"bad")])
    assert len(loaded.docs) == 2 and loaded.index is prior
    with pytest.raises(Problem):
        loaded.process_file([("c.txt", b"z" * 600001)])
    assert loaded.index is prior


def test_no_docs_and_request_limits(session):
    with pytest.raises(Problem, match="document"):
        ask_question(session, "question")
    session.configure(Config(mode="bm25", requests_per_minute=1))
    session.process_file([("t.txt", b"data")])
    assert session.encoder is None
    ask_question(session, "data", evidence_only=True)
    with pytest.raises(Problem, match="limit"):
        ask_question(session, "data", evidence_only=True)
    session.configure(Config())
    assert session.encoder and session.search("data").hits
    assert not session.history


@pytest.mark.parametrize(
    "raw",
    [
        "S9|Made up.",
        "S1|Real [S2]",
        "S1|Made up p. 777",
        "S1|See report.pdf",
        "S1|<script>",
        "[S1] no delimiter",
        "S1,S99|Partly valid.",
    ],
)
def test_invented_provenance(loaded, raw):
    emitted = []
    result = ask_question(loaded, "red", provider=lambda *_: iter([raw]), emit=emitted.append)
    assert result.answer == ABSTAIN and not emitted
