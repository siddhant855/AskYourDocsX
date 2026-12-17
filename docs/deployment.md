# Run and deploy AskYourDocsX

## Local CPU setup

Use a fresh Python 3.11 environment and run commands from the directory containing `app.py`. The locks target 64-bit Linux and Windows on x86. Only the Linux installation was executed here. The Windows lock was resolved for that platform. A local key is optional until you request generated answers.

### Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r locks/linux-py311.txt
python -m pip check
test -e .env || cp .env.example .env
python -m streamlit run app.py
```

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r locks\windows-py311.txt
.\.venv\Scripts\python.exe -m pip check
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open [localhost](http://localhost:8501). The full platform locks include development, evaluation and Python OCR packages. For a Linux runtime without test or evaluation tools use `locks/runtime-linux-py311.txt`. Direct dependency lists are `requirements.txt`, `requirements-eval.txt`, `requirements-ocr.txt` and `requirements-dev.txt`. Browser automation is a separate opt-in dependency. Do not install multiple platform locks in one environment.

## Credentials, limits and models

Keep `GROQ_API_KEY` only in your local ignored `.env`, server environment or top-level Streamlit Secrets. The process environment takes precedence. Restart after editing. The default `GROQ_MODEL` is `openai/gpt-oss-20b`, listed on [Groq's model page](https://console.groq.com/docs/model/openai/gpt-oss-20b). Check [current availability and account access](https://console.groq.com/docs/models) before use. Groq lists the old Llama 3.1 8B identifier under enterprise access. The client reads only visible content and usage from [chat completion events](https://console.groq.com/docs/api-reference). The default output cap includes reasoning tokens according to provider accounting. Increase the cap and window together if answers are truncated.

- `PRESET=standard` loads BGE on first use. `PRESET=lightweight` selects MiniLM, CPU, eight-item batches, eight rerank candidates and a smaller default chunk count. `PRESET=advanced` starts with reranking. Explicit settings override preset values. Remove conflicting lines like `BATCH`, `DEVICE` and `MAX_CHUNKS` from a copied sample file to use preset defaults.
- `MODE=bm25` and recursive chunking need no neural weights. Dense or hybrid mode downloads one bi-encoder. The comparison view or reranked mode can fetch the cross-encoder. The standard BGE and reranker weight files together are about 224 MB, plus package and cache overhead. First load and inference can take longer than subsequent requests.
- For offline inference run `python -m scripts.fetch_models --dir models` once while connected. The command fetches fixed revisions, validates SHA-256 files and leaves conflicting existing files untouched. The `--model` choices are `bge`, `mini`, `cross` and `all`. Set `MODEL_DIR=models` and `HF_HUB_OFFLINE=1` in the environment for subsequent use. Keep this directory operator-controlled. Only load trusted model files.
- CPU locks include CPU PyTorch. GPU use requires a separate environment with a matching [CUDA build of PyTorch](https://pytorch.org/get-started/locally/) in place of that CPU wheel. Keep the application versions compatible and run `python -m pip check` and model tests. `DEVICE=auto` selects CUDA when available with CPU fallback. FAISS stays on CPU. GPU execution was not verified.
- `MAX_MB` sets the per-file limit. Keep Streamlit's `server.maxUploadSize` aligned. Defaults include 100 pages, 10 documents, 600,000 extracted characters, 2,000 chunks, a 1,000-character question, 30 idle minutes and 12 submissions per minute per session. They do not provide an authenticated global rate limit. Avoid exposing this directly to hostile traffic.
- Set `OCR=true` or enable the sidebar setting before processing. Install Tesseract on the server and ensure `tesseract --version` works. Debian users can install `tesseract-ocr`. On Windows add the Tesseract installation directory to PATH. Install `requirements-ocr.txt` if using the smaller runtime. English recognition and simple layouts are the tested cases.

## Docker

The image targets Linux x86-64, runs as UID 1000 and uses a Streamlit health endpoint. Create a local ignored `.env` first. The build context uses an allowlist. Never put user material into benchmark folders.

```bash
docker build -t askyourdocsx .
docker run --rm --env-file .env -p 127.0.0.1:8501:8501 askyourdocsx
```

For OCR add `--build-arg WITH_OCR=1` to the build. A container cannot use a host `MODEL_DIR` unless you mount it and point the variable to a container path. Omit the variable for first-use downloads. The running image contains the dashboard and bundled results. Run the optional evaluation CLI from a development environment with psutil installed. No local Docker daemon was available for a build. The CI workflow includes the build and health request.

## Hugging Face Docker Space

These instructions were checked against the official [Docker Spaces guide](https://huggingface.co/docs/hub/spaces-sdks-docker), [configuration reference](https://huggingface.co/docs/hub/spaces-config-reference) and [Spaces overview](https://huggingface.co/docs/hub/spaces-overview). There is no verified hosted instance of this revision.

1. Check current plan eligibility, hardware cost and visibility before creating any Space. Compute Spaces may require a paid plan even with CPU Basic. Use a private Space while testing.
2. Choose the Docker SDK. Copy the root Dockerfile, Docker ignore file, runtime lock, OCR requirements, app, `core/`, `ui/`, `evaluation/`, `benchmarks/` and `.streamlit/config.toml`. Use only reviewed synthetic results. The included README already declares Docker and port 8501 in its YAML header. Preserve these fields if adapting a Space's existing README.
3. Add `GROQ_API_KEY` through Space Settings → Secrets. Configure model and preset through Variables. Start in evidence-only mode without a key to check the public sample first. Keep defaults for model downloads unless trusted files are provisioned.
4. Rebuild and review the Space logs for startup and memory errors. Verify `/_stcore/health`, upload a synthetic text file, inspect results in a second independent session, delete it and check a fresh reload. Run a single synthetic generated query only after confirming access and cost.
5. CPU Basic documentation describes two CPU cores, 16 GB RAM and 50 GB of nonpersistent disk by default. Capacity, plan rules and sleep policy can change. Cold starts may need new downloads. Restarts discard session data. Never rely on ephemeral disk for durable documents. Choose smaller limits or BM25 on constrained hosts.

## Troubleshooting

| Symptom | Check |
|---|---|
| No readable text | Check encoding, file type and encryption. Use OCR for image-only pages |
| Model unavailable | Confirm network and writable cache, SHA-256 manifest or local folder structure. Try BM25 while resolving the issue |
| Groq rejects a model | Confirm identifier, account access and context budget. Keep keys out of logs |
| No answer despite passages | Inspect text, line rejections and context budget. The optional overlap check can reject valid paraphrases |
| Slow comparison | Initial downloads, one bounded inference worker and pair scoring dominate. Reduce candidate count or choose hybrid |
| Upload interrupted | Check Streamlit limits, workspace caps and reverse-proxy request limits |
| Reruns lose documents | A new browser session, disconnect or server restart can discard RAM-only data |
