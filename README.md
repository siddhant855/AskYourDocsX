# AskYourDocsX
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://askyourdocsx.streamlit.app/)

**Live Application:** [Try AskYourDocsX](https://askyourdocsx.streamlit.app/)

## Application Preview

[![AskYourDocsX Dashboard](docs/screenshots/dashboard.webp)](https://askyourdocsx.streamlit.app/)

**Hybrid Retrieval-Augmented Generation for multi-document question answering**

AskYourDocsX is a Python and Streamlit application that enables users to query documents in natural language and receive evidence-linked answers. It combines semantic search, keyword retrieval, rank fusion and neural reranking with Groq-hosted language model inference.

The project extends an initial document-chat application into a modular, benchmark-driven RAG system, with an emphasis on retrieval quality, reproducibility and transparent evaluation.

## Highlights

- **95.1% Recall@5** on the held-out synthetic retrieval benchmark.
- **8.1% relative recall improvement** over BM25 (7.1 percentage points, using rounded scores).
- **100 benchmark questions** across nine documents, with 320 held-out question-method evaluations.
- Four retrieval strategies evaluated under a common experimental setup.
- Live Groq integration test passed on Windows.

## Features

- Multi-document ingestion: PDF, DOCX, TXT, Markdown, CSV and XLSX.
- Optional OCR for scanned PDFs and PNG/JPEG images (requires Tesseract).
- Fixed-size, recursive and semantic chunking strategies.
- FAISS dense retrieval with BGE or MiniLM embeddings.
- BM25 lexical retrieval and weighted Reciprocal Rank Fusion (RRF).
- Optional cross-encoder reranking of candidate passages.
- Context budgeting, conversational question processing and source citations.
- Citation validation and abstention when sufficient evidence is unavailable.
- Session-scoped document indexes, duplicate detection and upload limits.
- Comparative retrieval experiments and exportable evaluation reports.

## Architecture

```mermaid
flowchart TD
    A[Document uploads] --> B[Text extraction and optional OCR]
    B --> C[Chunking and source metadata]
    C --> D[Embedding model and FAISS]
    C --> E[BM25 index]
    Q[User question] --> P[Query processing]
    P --> D
    P --> E
    D --> F[Weighted reciprocal rank fusion]
    E --> F
    F --> G[Optional cross-encoder reranking]
    G --> H[Top-k evidence and context budget]
    H --> I[Groq LLM]
    I --> J[Citation validation and answer]
```

Dense-only and BM25-only modes bypass fusion and reranking. Hybrid mode bypasses the cross-encoder.

### Retrieval strategies

| Strategy | Description |
|---|---|
| Dense | Semantic similarity search over FAISS embeddings |
| BM25 | Lexical relevance using term frequencies and document statistics |
| Hybrid | Weighted fusion of dense and sparse rankings |
| Hybrid + reranking | Cross-encoder relevance scoring over fused candidates |

Weighted reciprocal rank fusion combines rankings using the score `sum(weight / (constant + rank))`, with contributions from lists containing the candidate. This avoids requiring dense and lexical scores to share the same scale.

## Technology stack

| Layer | Technology |
|---|---|
| Language and interface | Python 3.11, Streamlit |
| Embeddings | BAAI/bge-small-en-v1.5, all-MiniLM-L6-v2 |
| Vector search | FAISS |
| Sparse retrieval | BM25 |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| Generation | Groq API, configurable model (default: openai/gpt-oss-20b) |
| Model runtime | Sentence Transformers, Transformers, PyTorch |
| Document processing | PyMuPDF, python-docx, openpyxl, Tesseract OCR |
| Evaluation and visualization | NumPy, pandas, Plotly, pytest |

## Benchmark results

The benchmark uses nine fictional documents containing 64 labelled passages or rows. The 100 questions cover factual, numerical, multi-document, table, paraphrased, multi-hop, ambiguous and unanswerable queries. Twenty questions are reserved for development and 80 for held-out testing.

### Held-out retrieval performance

| Retrieval method | Recall@5 | MRR@5 | nDCG@5 | Median latency | p95 latency |
|---|---:|---:|---:|---:|---:|
| Dense (FAISS) | 94.2% | **0.921** | **0.906** | 28.29 ms | 36.73 ms |
| BM25 | 88.0% | 0.892 | 0.863 | **0.11 ms** | **0.29 ms** |
| Hybrid (RRF) | 94.9% | 0.904 | 0.902 | 28.33 ms | 37.92 ms |
| Hybrid + reranking | **95.1%** | 0.914 | 0.904 | 186.96 ms | 244.97 ms |

All four methods completed the retrieval-only experiment without reported errors. Rank metrics exclude eight unanswerable test questions, leaving 72 scored questions per method. Timings are retrieval-only, include first use within the process, and were measured on Linux with CPU inference and two configured threads. They are not end-to-end LLM response times.

### Findings

- Hybrid retrieval improves recall over BM25 while retaining latency close to dense search.
- Reranking achieves the highest observed recall, at additional computational cost.
- Dense retrieval achieves the highest MRR and nDCG in this experiment.
- The paired bootstrap interval for reranking minus dense Recall@5 includes zero (difference +0.009; 95% interval [-0.009, 0.035]). A reliable improvement over dense retrieval has not been established.

### Reproducibility and limitations

The corpus and reference questions are synthetic. Development and test questions are disjoint but share the same document collection. Results therefore measure question generalization on a known corpus, not performance on unseen organizations or document layouts. No independent human annotation was performed.

Measured results, raw rankings, configuration, source hashes and latency reports are included in [benchmarks/runs/test](benchmarks/runs/test/). See [benchmark documentation](benchmarks/README.md) for dataset details.

## Getting started

### Windows (PowerShell)

```powershell
git clone https://github.com/siddhant855/AskYourDocsX.git
cd AskYourDocsX
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r locks/windows-py311.txt
Copy-Item .env.example .env
notepad .env
```

Obtain an API key from [Groq Console](https://console.groq.com/keys) and set it inside `.env`:

```dotenv
GROQ_API_KEY=your_api_key_here
```

Never commit the `.env` file or real credentials. The first run downloads the configured Hugging Face models. On slow connections, preload the exact pinned models:

```powershell
python -c "from core.embeddings import resource; from core.config import BGE; resource(BGE, 'cpu')"
python -c "from core.embeddings import resource; from core.config import CROSS; resource(CROSS, 'cpu')"
```

Launch the Streamlit application using its entry-point script (for example, `streamlit run app.py` if the entry point is `app.py`). Upload documents, process them, select a retrieval mode and ask a question.

## Run the evaluation

Retrieval-only evaluation does not require a Groq API key.

```bash
python -m evaluation.evaluate --mode all --split dev --retrieval-only
python -m evaluation.evaluate --mode all --split test --retrieval-only
```

To evaluate live answer generation with a configured API key:

```bash
python -m evaluation.evaluate --mode all --split dev --generate
```

Results are written to `results/dev/` or `results/test/` by default. Use `--output` to preserve separate runs. Live generation can consume API quota or incur charges. Inspect failures before running the larger held-out generation experiment.

## Testing

```bash
python -m pytest -m "not live"
python -m pytest -m live -rs -v
```

The live test requires a valid Groq API key available to the process. In PowerShell, it can be loaded from `.env` without printing it:

```powershell
$env:GROQ_API_KEY = python -c "from dotenv import dotenv_values; print(dotenv_values('.env').get('GROQ_API_KEY') or '')"
```

## Project structure

```text
AskYourDocsX/
├── core/          # Ingestion, chunking, retrieval, fusion, generation and sessions
├── evaluation/    # Benchmark runner, metrics and comparative reports
├── benchmarks/    # Synthetic corpus, reference questions and measured runs
├── tests/         # Automated tests
├── locks/         # Pinned dependencies
├── docs/          # Project and evaluation documentation
└── .env.example   # Configuration template without credentials
```

## Current limitations and roadmap

- Live generation has been tested, but development runs encountered false abstentions and API quota failures.
- Existing generation scores are proxies; validated semantic answer accuracy and claim-level hallucination reduction are not yet established.
- Improve evidence handling, numerical reasoning evaluation and citation entailment checks.
- Add rate-limit-aware pacing, incremental result persistence and resumable evaluation.
- Complete the held-out generation benchmark and report correctness, groundedness, coverage, latency and cost.

## Privacy

Document indexes are session-scoped. When generation is enabled, selected document passages and questions are sent to Groq for inference. Do not upload confidential documents unless authorized to share them with the inference provider. Keep credentials, private uploads and generated private indexes out of version control.


