"""Run the fixed corpus without accessing private uploads or chat sessions."""

import argparse
import hashlib
import os
import platform
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import psutil
from dotenv import load_dotenv

from core.config import MODES, REVISIONS, Config, Problem
from core.context_builder import build_context
from core.rag_pipeline import Turn, generate
from core.session_manager import Session

from .compare import report
from .dataset import BENCH, dataset, files, gold, passage
from .metrics import generation, retrieval


def evaluate_one(session: Session, q: dict, c: Config, key: str) -> dict:
    start = perf_counter()
    row: dict = dict(
        id=q["id"],
        question=q["question"],
        category=q["category"],
        mode=c.mode,
        answerable=q["answerable"],
        gold=gold(q),
        ranked=[],
        error="",
    )
    try:
        search = session.search(q["question"], c)
        row.update(retrieval_ms=search.retrieval_ms, rerank_ms=search.rerank_ms)
        if search.fallback:
            raise Problem("Reranker unavailable, excluded from quality metrics.")
        ranked = [passage(ch) for ch in search.hits]
        row.update(ranked=ranked, **retrieval(ranked, row["gold"]))
        if key:
            turn = Turn(q["question"], c.mode, search, build_context(q["question"], search.hits, c))
            if turn.context.sources:
                generate(turn, c, key)
            row.update(
                answer=turn.answer,
                generation_ms=turn.generation_ms,
                rejected=turn.rejected,
                **turn.usage,
                **generation(turn, q),
            )
            if (
                os.getenv("INPUT_USD_PER_MILLION")
                and os.getenv("OUTPUT_USD_PER_MILLION")
                and {"prompt_tokens", "completion_tokens"} <= turn.usage.keys()
            ):
                row["estimated_usd"] = (
                    float(os.environ["INPUT_USD_PER_MILLION"]) * row["prompt_tokens"]
                    + float(os.environ["OUTPUT_USD_PER_MILLION"]) * row["completion_tokens"]
                ) / 1e6
    except Problem as exc:
        row["error"] = str(exc)
    row.update(
        total_ms=(perf_counter() - start) * 1000, rss_mib=psutil.Process().memory_info().rss / 2**20
    )
    return row


def run(mode: str, split: str, out: Path, key: str = "", preset: str = "standard"):
    questions = dataset(split)
    modes = list(MODES) if mode == "all" else [mode]
    c = Config.load(
        {
            "PRESET": preset,
            "MODE": modes[0],
            "DEVICE": os.getenv("DEVICE", "cpu"),
            "GROQ_MODEL": os.getenv("GROQ_MODEL", Config.groq_model),
        }
    )
    session = Session(c)
    corpus = files()
    process = psutil.Process()
    samples = []
    stop = Event()

    def sample():
        while not stop.is_set():
            samples.append(process.memory_info().rss / 2**20)
            stop.wait(0.05)

    monitor = Thread(target=sample, daemon=True)
    monitor.start()
    try:
        t = perf_counter()
        session.process_file(corpus)
        processing = (perf_counter() - t) * 1000
        if not session.index:
            raise Problem("Empty benchmark.")
        if len({passage(x) for x in session.index.items.values()}) != len(session.index.items):
            raise ValueError("The benchmark requires one chunk per labelled passage.")
        rows = []
        for i, q in enumerate(questions):
            # Rotate the first method to reduce ordering bias.
            for variant in modes[i % len(modes) :] + modes[: i % len(modes)]:
                rows.append(evaluate_one(session, q, replace(c, mode=variant), key))
    finally:
        stop.set()
        monitor.join()
    meta = dict(
        split=split,
        questions=len(questions),
        chunks=len(session.index.items),
        generation="Groq requested. Inspect errors and proxy scores."
        if key
        else "Generation pending. Retrieval only.",
        modes=modes,
        processing_ms=processing,
        embedding_ms=session.embed_ms,
        peak_rss_mib=max(samples + [process.memory_info().rss / 2**20]),
        config=asdict(c),
        models=REVISIONS,
        python=platform.python_version(),
        system=platform.system(),
        threads=os.getenv("OMP_NUM_THREADS"),
        packages={
            p: version(p)
            for p in ("torch", "faiss-cpu", "sentence-transformers", "numpy", "transformers")
        },
        hashes={
            name: hashlib.sha256(data).hexdigest()
            for name, data in [*corpus, ("questions.json", (BENCH / "questions.json").read_bytes())]
        },
    )
    report(rows, out, meta)
    if any(r["error"] for r in rows):
        raise SystemExit("Some requests failed. Review failure_analysis.md.")


def main():
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["all", *MODES], default="all")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument(
        "--preset", choices=["standard", "lightweight", "advanced"], default="standard"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--generate",
        action="store_true",
        help="Send benchmark questions and evidence to Groq. May incur charges.",
    )
    parser.add_argument(
        "--retrieval-only", action="store_true", help="Explicit default, no Groq calls."
    )
    args = parser.parse_args()
    key = os.getenv("GROQ_API_KEY", "") if args.generate else ""
    if args.generate and (args.retrieval_only or not key):
        parser.error("Generation requires a key and no --retrieval-only flag.")
    run(args.mode, args.split, args.output or Path("results") / args.split, key, args.preset)


if __name__ == "__main__":
    main()
