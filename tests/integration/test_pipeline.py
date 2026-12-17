import json
import os
from dataclasses import replace

import httpx
import pytest

from core.citations import ABSTAIN, label
from core.config import BGE, MINI, Config, Problem
from core.llm import response
from core.rag_pipeline import ask_question
from core.session_manager import Session
from evaluation.metrics import generation
from ui.components import highlight, transcript


def chunks(*args):
    yield "S1,S1|Red apples cost "
    yield "20 rupees.\nS1,S2|The two prices differ."
    args[-1]["total_tokens"] = 50


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_upload_search_and_multisource(loaded, mode):
    loaded.configure(replace(loaded.config, mode=mode))
    result = loaded.search("red apples blue")
    assert len(result.hits) == 2
    assert {x.source.name for x in result.hits} == {"a.txt", "b.txt"}
    assert ("fusion" in result.rankings) == (mode == "hybrid")


def test_stream_citations_and_history(loaded):
    pieces = []
    t = ask_question(
        loaded, "How much were red apples in 2024?", provider=chunks, emit=pieces.append
    )
    assert len(pieces) == 2 and t.answer == pieces[-1] and t.claims[0].refs == ("S1",)
    assert "a.txt" in t.answer and "b.txt" in t.answer and t.usage["total_tokens"] == 50
    assert "p." not in label(t.search.hits[0])
    assert t.answer.splitlines()[0] in transcript(loaded.history)
    follow = ask_question(loaded, "How does that compare to the previous year?", evidence_only=True)
    assert "2023" in follow.context.question and "red apples" in follow.context.question
    fresh = ask_question(loaded, "Where are blue pears?", evidence_only=True)
    assert fresh.context.question == fresh.question
    assert (
        "red"
        not in ask_question(
            loaded, "What about it?", rewrite=False, evidence_only=True
        ).context.question
    )


def test_rerank_and_fallback(loaded):
    cfg = replace(loaded.config, mode="rerank", candidates=2, final_k=1)

    def reverse(q, items, c):
        return [(item.id, float(i)) for i, item in enumerate(reversed(items))]

    def unavailable(*args):
        raise Problem("Unavailable")

    first = loaded.search("red").hits[0]
    result = loaded.index.search("red", cfg, loaded.encoder, reverse)
    assert result.hits[0] != first and result.rerank_ms > 0
    fallback = loaded.index.search("red", cfg, loaded.encoder, unavailable)
    assert fallback.fallback and fallback.hits == [first] and "rerank" not in fallback.rankings


def test_unanswerable_and_unsupported_numbers(loaded):
    loaded.configure(replace(loaded.config, verify=True))
    for text in ("UNKNOWN", "S1|Red apples cost 999 rupees.", "invalid format"):
        t = ask_question(loaded, "red", provider=lambda *_, line=text: iter([line]))
        assert t.answer == ABSTAIN
        assert generation(t, {"sources": []})["correct_abstention"] == int(text == "UNKNOWN")
    turn = ask_question(loaded, "red", provider=lambda *_: iter(["S1|Red apples cost 20 rupees."]))
    assert turn.claims and "a.txt" in turn.answer


def test_no_key_and_no_hits(loaded):
    with pytest.raises(Problem, match="GROQ"):
        ask_question(loaded, "red")
    assert not loaded.history
    loaded.configure(replace(loaded.config, mode="bm25"))
    assert ask_question(loaded, "unrelated").answer == ABSTAIN


def test_model_stream_and_retry(loaded, monkeypatch):
    sleeps = []
    monkeypatch.setattr("core.llm.time.sleep", sleeps.append)
    events = [
        {"choices": [{"delta": {"reasoning": "ignored", "content": "S1|Red apples."}}]},
        {"choices": [], "x_groq": {"usage": {"total_tokens": 41}}},
    ]
    responses = [
        httpx.Response(429, headers={"retry-after": "2"}),
        httpx.Response(503),
        httpx.Response(
            200,
            text="".join("data: " + json.dumps(event) + "\n" for event in events)
            + "data: [DONE]\n",
        ),
    ]

    def handler(request):
        body = json.loads(request.content)
        assert body["stream"] and not body["include_reasoning"]
        assert "unit-test-key" not in str(body)
        return responses.pop(0)

    def mock(*args):
        return response(*args, transport=httpx.MockTransport(handler))

    turn = ask_question(loaded, "red", "unit-test-key", provider=mock)
    assert turn.usage == {"total_tokens": 41} and sleeps == [2.0, 2.0]
    assert "ignored" not in turn.answer and "Red apples" in turn.answer


@pytest.mark.parametrize(
    "status,data",
    [
        (400, ""),
        (401, ""),
        (500, ""),
        (429, ""),
        (200, "data: bogus\n"),
        (200, 'data: {"error":"no"}\n'),
        (200, 'data: {"choices":[{"delta":{"content":"S1|Test."}}]}\n'),
    ],
)
def test_provider_failure(loaded, status, data):
    loaded.configure(replace(loaded.config, retries=0))

    def mock(*args):
        return response(
            *args, transport=httpx.MockTransport(lambda request: httpx.Response(status, text=data))
        )

    with pytest.raises(Problem) as err:
        ask_question(loaded, "red", "unit-test-key", provider=mock)
    assert "unit-test-key" not in str(err.value) and not loaded.history


def test_markup():
    shown = highlight("<b>apples</b> & pears", "apples")
    assert "<b>" not in shown and "<mark>apples</mark>" in shown and "&amp;" in shown


@pytest.mark.models
@pytest.mark.parametrize("model", [BGE, MINI])
def test_real_models(model):
    s = Session(
        Config(
            embedding=model, mode="rerank", device="cpu", strategy="semantic", minimum=1, overlap=0
        )
    )
    s.process_file(
        [
            (
                "city.md",
                b"# Geography\nLima is in Peru. The Andes border the city.\n# Food\nApples grow on trees.",
            )
        ]
    )
    result = s.search("Which country contains Lima?")
    assert not result.fallback and result.hits[0].source.section == "Geography"
    assert "Peru" in result.hits[0].text and "rerank" in result.rankings
    with pytest.raises(Problem):
        s.encoder.query("word " * 670)


@pytest.mark.live
def test_live_groq():
    key = os.getenv("GROQ_API_KEY")
    if not key:
        pytest.skip("Groq credentials absent")
    s = Session(Config(mode="bm25", groq_model=os.getenv("GROQ_MODEL", Config.groq_model)))
    s.process_file([("example.txt", b"Project Tulip began in 2023.")])
    t = ask_question(s, "When did Project Tulip begin?", key)
    assert "2023" in t.answer and "example.txt" in t.answer


def test_network_timeout_no_leak(loaded):
    loaded.configure(replace(loaded.config, retries=0))

    def timeout(request):
        raise httpx.ReadTimeout("private request")

    def provider(*args):
        return response(*args, transport=httpx.MockTransport(timeout))

    with pytest.raises(Problem, match="timeout") as error:
        ask_question(loaded, "red", "test-only", provider=provider)
    assert "private request" not in str(error.value)


def test_empty_stream_is_failure(loaded):
    def provider(*args):
        return response(
            *args,
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, text="data: [DONE]\n")
            ),
        )

    with pytest.raises(Problem, match="no answer text"):
        ask_question(loaded, "red", "test-only", provider=provider)
    assert not loaded.history


def test_sources_and_metrics(loaded):
    turn = ask_question(loaded, "red", provider=lambda *_: iter(["S1|Red apples cost 20 rupees."]))
    q = {
        "sources": [{"doc_id": "a.txt", "section": "", "row": None, "page": None}],
        "expected_answer": "Red apples cost 20 rupees.",
        "question": "What do red apples cost?",
    }
    scores = generation(turn, q)
    assert (
        scores["citation_coverage"] == scores["correctness_f1"] == scores["faithfulness_proxy"] == 1
    )
    assert scores["context_precision"] == 0.5


def test_abstention_cannot_be_reversed(loaded):
    result = ask_question(loaded, "red", provider=lambda *_: iter(["UNKNOWN\nS1|New claim."]))
    assert result.abstained and result.answer == ABSTAIN and result.rejected == 1


def test_budget_preserves_page_and_table_labels():
    import pymupdf

    s = Session(Config(mode="bm25"))
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((70, 90), "Apples")
        data = pdf.tobytes()
    s.process_file([("report.pdf", data), ("cost.csv", b"Item,Price\nApples,12")])
    labels = {label(c) for c in s.search("apples").hits}
    assert labels == {"report.pdf, p. 1", "cost.csv, row 2"}
