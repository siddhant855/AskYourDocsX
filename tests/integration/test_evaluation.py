import json
from collections import Counter

import pandas as pd

from evaluation.dataset import dataset, files
from evaluation.evaluate import run


def test_benchmark():
    dev, test = dataset("dev"), dataset("test")
    assert len(dev) == 20 and len(test) == 80
    assert set(q["id"] for q in dev).isdisjoint(q["id"] for q in test)
    assert sorted(Counter(q["category"] for q in dev + test).values()) == [10] * 5 + [15, 15, 20]
    assert all(not name.endswith("json") for name, _ in files())


def test_offline_report(tmp_path):
    run("bm25", "dev", tmp_path)
    assert len((tmp_path / "raw_results.jsonl").read_text(encoding="utf8").splitlines()) == 20
    assert pd.read_csv(tmp_path / "retrieval_metrics.csv").mrr.count() == 18
    assert pd.read_csv(tmp_path / "generation_metrics.csv").correctness_f1.isna().all()
    assert json.loads((tmp_path / "manifest.json").read_text())["chunks"] == 64
    assert (tmp_path / "tradeoff.plotly.json").exists()


def test_reference_arithmetic():
    """Recompute the lead quantity of every numerical reference from the checked source text."""
    import re
    from decimal import Decimal

    def quantities(text):
        return [
            Decimal(v) for v in re.findall(r"\b\d+(?:\.\d+)?\b", text) if v not in {"2023", "2024"}
        ]

    cases = {q["id"]: q for q in dataset("dev") + dataset("test") if q["category"] == "numerical"}
    calculations = {
        "Q021": lambda n: n[0] - n[1],
        "Q022": lambda n: n[0] + n[1],
        "Q023": lambda n: n[0] * n[1] / 100,
        "Q024": lambda n: 100 * n[1] / n[0],
        "Q025": lambda n: n[0] - n[1],
        "Q026": lambda n: n[1] - n[0],
        "Q027": lambda n: n[0] * n[1] / 60,
        "Q028": lambda n: n[0] * n[1] / 60,
        "Q029": lambda n: n[0] * 3,
        "Q030": lambda n: n[1] / n[0],
        "Q031": lambda n: n[0] - n[1],
        "Q032": lambda n: 100 * n[0] / (n[0] + n[1]),
        "Q033": lambda n: 100 * (n[0] - n[1]) / n[0],
        "Q034": lambda n: n[0],
        "Q035": lambda n: n[1],
    }
    assert cases.keys() == calculations.keys()
    for key, q in cases.items():
        values = quantities(" ".join(s["passage"] for s in q["sources"]))
        assert calculations[key](values) == quantities(q["expected_answer"])[0], key


def test_recorded_runs_match_corpus_and_raw_rows():
    import hashlib

    from evaluation.dataset import BENCH
    from evaluation.metrics import retrieval

    inputs = dict(files())
    inputs["questions.json"] = (BENCH / "questions.json").read_bytes()
    expected = {name: hashlib.sha256(data).hexdigest() for name, data in inputs.items()}
    for folder in (BENCH / "runs").iterdir():
        if not folder.is_dir():
            continue
        meta = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
        assert meta["hashes"] == expected
        cases = dataset(meta["split"])
        lines = (folder / "raw_results.jsonl").read_text(encoding="utf8").splitlines()
        rows = list(map(json.loads, lines))
        assert len(rows) == len(cases) * len(meta["modes"])
        assert {(r["id"], r["mode"]) for r in rows} == {
            (q["id"], m) for q in cases for m in meta["modes"]
        }
        for r in rows:
            assert not r["error"]
            assert all(r[k] == v for k, v in retrieval(r["ranked"], r["gold"]).items())
